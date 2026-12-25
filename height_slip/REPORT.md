# Height slip: result (2026-12-25, this PC, $0)

**Verdict by the lines fixed in [PLAN.md](PLAN.md): STOP. The squashed heights came from our old prompt, not from a general fault in the model or engine.**

Qwen4-35B-A3B on Strata, 588 questions, new pictures. Raw answers: `results/qwen4_strata.jsonl`. Tags: [M] measured, [after] looked at after the run.

| Set-up | Right | Height slips among testable clicks |
|---|---|---|
| One picture, new prompt (`solo`) | 118 of 120 | 2% |
| Two pictures, **new prompt** (`after`) | **120 of 120** | **0 of 112** |
| Same two pictures, **old prompt** (`old`) | **95 of 120** | 12 of 104 = 12% |
| 4 tiles, old prompt (`tiles_old`) | 32 of 40 | 7 of 39 = 18% |
| 4 tiles, old prompt without example answers (`tiles_noex`) | 27 of 40 | 4 of 31 = 13% |
| Same screens as one picture, old prompt (`tiles_full`) | 40 of 40 | 0 |
| Real app crops, one picture / two pictures, new prompt | 38 / 36 of 54 | 15% / 12% |

## The lines
1. **STOP:** `after` slips in 0%, under the 10% line.
2. A second picture alone does no harm: `solo` and `after` are level, on drawn and on real pictures.
3. and 4. Not reached. No other model or engine was run, as the plan says.
5. **0.72 is real on tiles** (7 of 7 slips at 0.71-0.73), not on small crops (3 of 12).
6. **OUR PROMPT:** `old` and `tiles_old` are both over 10%. The example answers are not the cause, `tiles_noex` slips too.

## What 0.72 was [after]
On tiles the model sometimes answers in **pixels** instead of 0-1000, separately for x and y. A tile is 704 or 736 pixels high, so y comes out at about 0.72. When x flips too, it is 1.28 times too big, which is where answers like 1044 come from. This explains 19 of the 21 wrong tile clicks. On small crops it explains only 6 of 25; the rest is open.

## Limits
- One model on one engine. Which part of the old wording does it is not known. The new prompt has plain labels, names the picture to look in, and is shorter.
- Naming the picture makes the task easier than a real crop step, where the model must choose the picture itself.

## For the Delta Vision record
Part of the accuracy lost on crops came from our prompt: on identical pictures the new wording won 25 and lost 0 of 120. The kill still stands on speed (about 31 ms saved per step), but "crops are less accurate" was measured with a prompt that hurt them.
