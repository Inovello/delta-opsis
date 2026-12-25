# Ira Finis: testing changed-region vision on a local 32 GB click model

I wanted to see if sending only the changed parts of a desktop screenshot ("Delta Vision") would make a local computer-use model fast enough to feel real-time on a single 32 GB GPU. It barely saved any time once I compared it against a slightly smaller full screen, so I stopped the project and wrote down the numbers.

This repo is a finished test log from December 23 to 25, 2026. The three short GPU rentals cost about $2.68 total.

## Setup

A normal vision agent sends a full screenshot before every click. The idea here was to send one full screen, keep it in the engine's prefix cache, and then append only the cropped regions that changed after each action. Before running the rentals, I set a latency target of at most 300 ms at p50 and 400 ms at p95 per step.

Everything below ran Qwen4-35B-A3B (RadixArk's NVFP4 checkpoint) on vLLM on a single rented RTX 5090 (32 GB), with thinking turned off and one request at a time. Timings measure from sending the HTTP request to the last token of the click output, excluding screen capture and network latency.

## Measured speed

| One step | p50 / p95 | Samples |
|---|---|---|
| Full screen, 2560x1440, PNG | 556 / 618 ms | 16 |
| Full screen, 1920x1088, PNG | 335 / 390 ms | 50 |
| Full screen, 1920x1088, raw PPM from local disk | **308 / 376 ms** | 50 |
| Changed regions only, old images resent | 192 to 266 / 229 to 289 ms | 42 per size |
| Changed regions only, old images sent by id (earlier rental) | 174 to 191 / 189 to 208 ms | 42 per size |

The fastest full-screen path misses the 300 ms p50 target by 8 ms and stays under the 400 ms p95 line. A separate set of 100 real app screenshots sent as PNG at the same token budget ran at 334 / 402 ms.

Resizing from 1440p down to 1088p barely moved accuracy on standard 16:9 app screens (32 down to 31 of 55 clicks right), though it hurt on ultra-wide 32:9 screens (16 down to 11 of 28).

In the multi-turn chats that changed-region streaming needs, 0 of 20 test flows got stuck once chats always opened with a real click, after an earlier layout lost 3 of 20. Prefix cache reuse stayed at or above 98.5% with the final flags. A stateless full screen needs no chat history and reuses nothing.

Cutting images into patches with 8 CPU threads instead of 1 might bring the local PPM full screen down to about 285 ms. That is an estimate from timing the preprocessing step on a desktop CPU only; I never ran it on the 5090.

## Why I killed Delta Vision

When I replayed these timings across 286 real desktop actions logged from normal Windows use, only 55% of steps could actually be sent as crops (the rest were window switches or large changes that still forced a full screen). Across the whole session, changed regions saved **31 ms per step** on average, about 10% of a full-screen step. Re-enabling image ids would raise that saving to about 70 ms, but I never proved that image ids keep click accuracy intact.

Carrying multi-turn chat state, cache management, and stuck-chat guards for 31 ms did not make sense. On the 20 synthetic multi-step flows, crop steps hit 241 of 310 (77.7%), while full-screen steps hit 90 of 90 at 2560x1440 on the pod and 87 of 89 at 1920x1088 on my home PC. Those were different steps inside the flows, so the gap is only a rough comparison.

One correction to my earlier notes: part of the accuracy drop on crops came from my own prompt wording, not the model. On the exact same two-image test set, switching to a cleaner prompt moved hits from 95 to 120 out of 120, with 0 height slips across 112 testable clicks. On four-tile screens, the old prompt caused the model to answer in tile pixels (704 to 736 px tall) instead of 0 to 1000. Because the 77.7% pod score used an intermediate wording that the follow-up test did not isolate, how much of that gap was still the prompt is untested. Either way, the kill decision holds on speed alone.

## Notes on the serving setup and an upstream vLLM bug

The 308 ms full-screen figure is just a 5090 timing data point, not a new serving trick. Both flags I used, `max_prefill_cudagraph_capture_tokens: 1024` and `--encoder-cache-size 8192`, are already documented in vLLM ([official recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml), [#65973](https://github.com/vllm-project/vllm/issues/65973), [#65534](https://github.com/vllm-project/vllm/pull/65534)), and my launch command started from [#71847](https://github.com/vllm-project/vllm/pull/71847). Prompt graphs did not speed up full screens at all (1440p took 557 ms without them and 564 ms with them); the full-screen gain came from the smaller image (221 ms) and reading raw PPM locally (27 ms). Prompt graphs did cut crop latency by about 130 ms.

While testing an alternate checkpoint (`IteraCompute/Agent-Venus-35BA3B-NVFP4`), I also hit a weight-loading mismatch: 10,178 of 10,240 experts store different global scales for their gate and up halves, up to 4.7 times apart, and vLLM applies the first half's scale to both while logging one warning. I reproduced this on CPU with vLLM's own loader code (the impact on live GPU outputs was not tested). Checked against vLLM `main` on 2026-12-25, the published file fails to load until one config target string is edited, after which the same scale mismatch triggers ([log](closeout/load_on_main.txt)). This is already tracked upstream since September 2, 2026 in [#54974](https://github.com/vllm-project/vllm/issues/54974), with open fixes in [#55073](https://github.com/vllm-project/vllm/pull/55073) and [#68809](https://github.com/vllm-project/vllm/pull/68809).

## Repo layout

| Path | What is inside |
|---|---|
| `kt1b/` | Benchmark scripts, [vLLM launch flags](kt1b/pod/serve_vllm.sh), raw JSONL logs from the rentals quoted above, and the [CPU loader check](kt1b/prep_pod2/prove_load.py) |
| `height_slip/` | The prompt-bug follow-up: [plan](height_slip/PLAN.md), [report](height_slip/REPORT.md), raw outputs, and scorer |
| `closeout/` | [Upstream issue checks](closeout/upstream_checks.json) from 2026-12-25, pod timestamps, and checkpoint scale scan |
| [`verify_closeout.py`](verify_closeout.py) | Recomputes every number in this README from the raw logs and checks public files for leaks |

Raw screenshots, full server logs, and private working notes stay excluded by `.gitignore`. Anyone cloning the repo can re-verify every number with `python verify_closeout.py`, though rerunning the GPU rentals or CPU loader check requires downloading the models separately.
