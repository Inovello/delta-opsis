# Height slip: plan, written before any scored run (2026-12-25)

**Question.** When a model gets more than one picture, does it get x right and y wrong, and is that the model or an engine bug?

**Where it came from.** Old logs, looked at after the fact: on 4-tile screens Qwen4 had 28 of 42 testable clicks right and 13 at about 0.72 of the true height. So 0.72 is a guess to be tested here, not a finding.

**Already explained by others (checked 2026-12-25):** llama.cpp stretched Qwen3-VL's position grid on non-square pictures (issue 16880, fixed by PR 25781, merged 2026-07-21). vLLM had wrong boxes from a Triton bug (issue 29595). Both are per-picture faults, so they would also hit the `solo` arm.

## Pictures
- **Synthetic:** new drawn panels with labelled buttons, exact boxes, 8 sizes: 448x128, 352x320, 800x352, 1600x256, 1280x704, 640x640, 1024x1024, 512x1088. All multiples of 32, so no engine has to resize.
- **Real:** crops of the same 8 sizes cut from 16:9 ScreenSpot-Pro screens. These screens were used before, the crops were not.

## Arms (the question and the target picture are identical in all of them; the target is always "Image 1")
| Arm | What comes before the target picture |
|---|---|
| `solo` | nothing |
| `after` | a 2560x1440 screen |
| `after_small` | a 1280x736 screen |
| `twin` | another picture of exactly the same size |
| `remind` | as `after`, plus the reminder line from Pod 1 |
| `edge` | as `after`, plus: "In Image 1 the top edge is y=0 and the bottom edge is y=1000, whatever its shape." |

## Counting
- **Testable** = `solo` got it right, `after` got x right, and the target is low enough that y and 0.72 y cannot both hit.
- **Slip** = x right, y outside the box by more than 15 of 1000.
- Per model, over the synthetic set. Real crops are reported next to it.

## Lines, fixed now
1. **STOP** if fewer than 10% of testable `after` clicks slip on Qwen4.
2. **Not the model** if `solo` slips as often as `after`, or if Qwen4 slips on only one of its two engines.
3. **Short write-up only** if no model outside Qwen4 slips in at least 10%.
4. **Fix passes** if `edge` (first choice) or `remind` repairs at least 95% of the slips and breaks at most 2% of the clicks that were right in `after`.
5. **0.72 is real** if at least half of the slips lie in 0.68-0.76. Rival rulers reported: h/1000, h/height of the first picture, h/w, square roots of these.

## Amendment, written after the first smoke test (4 synthetic pictures, Qwen4 on Strata) and before any scored run
In the smoke test `after` had the right height on the 3 larger pictures. My new prompt differs from the old one (no example answers, other labels, target picture named). So the old set-up is added as a positive control:

| Arm | What it is |
|---|---|
| `old` | the same synthetic target pictures, with Pod 1's system text, labels ("UPDATED region") and question, including its example answers `c 0 420 180` and `c 1 510 300` |
| `tiles_old` | 40 new 2560x1440 screens cut into the same 4 tiles as before, old prompt word for word (`run_tiles.py`) |
| `tiles_noex` | as `tiles_old`, but the question gives no example answers |
| `tiles_full` | the same 40 screens as one picture, old prompt |

**Added line 6: OUR PROMPT** if `after` stays under 10% but `old` or `tiles_old` slips in at least 10%. Then the cause sits in our wording or layout, and `tiles_noex` shows whether it is the examples.
Order: the arms that decide lines 1 and 6 run first on Qwen4. The other models only run if there is something to compare.
Correction before the scored run: tiles_noex drops the example answers from the system text as well.
