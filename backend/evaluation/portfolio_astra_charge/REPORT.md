# CHARGE portfolio comparison

One GPT‑6.3 Astra plan and one GPT‑6 Sol plan used the same CHARGE footage, creative brief, and separate cyberpunk soundtrack. The app reused timestamp-matched visual observations for 70 shots and the existing transcript. It requested 10 new GPT‑6 Luna observations. Each planner had an eight-turn limit.

| Model | Planning requests | Planning tokens | Planned beat error before → after trim adjustment | Beat error measured in the export |
| --- | ---: | ---: | ---: | ---: |
| `gpt-6.3-astra` | 7 | 56,854 | 63.3 → 51.8 ms | 69.3 ms |
| `gpt-6-sol` | 5 | 93,961 | 97.8 → 66.2 ms | 100.4 ms |

Both 20-second, 720p exports passed validation with zero timeline violations. Both planners anchored cuts to the score impacts at 5.062 and 11.958 seconds. The original source and soundtrack files are local to the evaluation workspace.

The shot index sampled 80 of 90 CHARGE shots through 262.708 seconds and 80 of 164 Tears of Steel shots through 734.167 seconds. The CHARGE brief excluded source time after 220 seconds for spoiler control. Both planners selected footage through roughly 127 seconds. Beat error measures proximity to estimated beats in one trial. Creative quality requires watching and listening to the exports.

- [Comparison metrics and model usage](comparison.json)
- [Creative brief](creative-brief.json)
- [Shared evidence usage](shared-evidence.json)
