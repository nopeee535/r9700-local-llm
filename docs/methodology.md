# How the numbers were taken

## Setup

- One card, one machine. No averaging over several systems.
- Speeds come from the server's own `timings` object (`predicted_per_second`, `prompt_per_second`), unless a table says wall clock.
- "Total" for several requests is the sum of the per-request speeds, unless noted.
- Prompt reading is measured with `cache_prompt: false`, so nothing comes from the prefix cache.
- The original prompts were in **German**, a mix of code and prose tasks. The scripts in [`bench/`](../bench/) are English versions, so expect somewhat different values.

## Limits

- **Few repetitions.** Most cells are 1–3 runs. With four parallel requests the total ranged from 89 to 100 t/s between identical runs. I treat differences below 10–15 % in parallel tests as noise.
- **Clock.** The card sometimes stays at a low clock ([details](r9700.md#the-clock-sometimes-stays-low)). Older tables may contain such runs. Where I know it, the text says so.
- **Drafters depend on the text.** Code drafts better than prose, so every drafter result needs both.
- **Warm-up.** The first request after a start is slower. Newer tests send one or two warm-up requests first.
- **Quality was not measured in depth.** Needle tests only show that a value can be found again. A few task sets with hidden tests are described on the model pages. They are too small for a ranking. So is the one public benchmark, [50 questions of GPQA Diamond](models/mistral-5-nano.md#gpqa-diamond-88--on-50-questions).
- **Model file sizes and quality figures** such as KLD come from the model cards, not from my own tests.

## Before you compare

1. Same prompts, same sampling, same output length.
2. Fresh start for every arm, then a warm-up.
3. Log clock, power, VRAM and GTT during the run.
4. Nothing else on the disk or the CPU. A parallel download slowed one of my prompt tests.
5. State the power limit. On this card it can be anything from 210 to 300 W.
