# Final hosted verification

December 6, 2026. One controlled run on the original 12-second synthetic source and rhythmic soundtrack, with an eight-second 16:9 brief. The run reused the matching four visual observations and three timestamped dialogue segments from the previous hosted evaluation. The configured vision and transcription models were `gpt-6-luna` and `whisper-1`. The cache hits incurred zero new source-analysis requests. Saved evidence is in `cached-vision.json` and `cached-transcript.json`.

## Hosted model activity

All 14 new requests reported `gpt-6-sol`. The harness disabled provider retries and capped the run at 16 requests, five turns per planner workflow, and one post-render revision. The provider did not return a dollar amount and rate inputs were unavailable.

| Stage | Requests | Input tokens | Output tokens | Total tokens | Request latency |
|---|---:|---:|---:|---:|---:|
| Initial plan | 5 | 17,476 | 2,584 | 20,060 | 22.942 s |
| Original critique | 2 | 3,677 | 975 | 4,652 | 11.411 s |
| Revision plan | 5 | 39,960 | 6,091 | 46,051 | 39.394 s |
| Revised critique | 2 | 4,360 | 1,022 | 5,382 | 11.326 s |
| Total | 14 | 65,473 | 10,672 | 76,145 | 85.073 s |

`hosted-calls.json` records model IDs, returned response IDs, tool names, token usage and request latencies. `agent-plan.json` and the persisted versions contain tool arguments, validation results and critique observations with evidence references.

## Result

- The harness injected a single out-of-range source timestamp into the first hosted submission. The validator returned five failures. The hosted model corrected the timeline on its next submission. The first response before injection is saved separately. The accepted timeline used four clips and one independent J-cut. Decoded audio correlation located a retained source-audio template at its planned 4.950-second output position, with a normalized correlation of 0.9263.
- The original MP4 ran for 8.000 seconds at 1280×720, measured −15.9 LUFS and passed validation. The critic returned **revise**, citing a static-looking opening and a long final hold.
- The one post-render revision reached a valid seven-clip plan after two inline rejections. Its MP4 also ran for 8.000 seconds at 1280×720 and passed at −16.1 LUFS. Rendered-output beat error went from 0.1143 to 0.1827 seconds. Sampled unexpected frozen flags went from two to one. The critic again returned **revise**, citing repeated color-bar imagery and a weak crescendo. The run retained the original at the revision limit.
- Revised evidence recovery fixed two local issues exposed by this run. The JPEG encoder needed full-range YUV, and the final one-frame scene needed a seek at or before the last frame rather than at the interval midpoint. The run resumed from the existing revision MP4, then obtained its first hosted critique. It used the same accept-or-retain policy in the recovery harness. Both failed local attempts are recorded in `run-before-recovery*.json`.

The actual renders are `outputs/daa74f929ce443b2ab20625087da65fc.mp4` (selected original) and `outputs/b1c319052194442faaf2e96e036a5869.mp4` (revision). The project database and both contact sheets are in this run directory. Frame similarity and critic assessments on synthetic footage should not be treated as evidence of creative quality on either film.

## Persistence and comparison

- Reopening the SQLite project restored the two hosted versions and both baselines. The workspace endpoint returned HTTP 200 and included the cached source transcript. All four MP4 URLs were served successfully, and the original MP4 matched its pre-revision SHA-256. Each comparison export returned HTTP 200 and four rows. See `http-verification.json`, `comparison.json` and `comparison.csv`.
- All four renders passed technical validation. Baseline A and B produced byte-identical MP4s on this fixture, each 8.070667 seconds with three detected output shots and 0.0975 seconds of measured beat error. The renders share the resolution and loudness target. The agent chose its own soundtrack fades and gains.
- The evaluation script recovered from an export snapshot serialization error by encoding nested API models and exporting the existing project. The recovery made zero hosted requests and repeated zero renders.
- Separate local regression after the frame fixes passed 13 tests with real FFmpeg enabled. Critic and planner fixtures in those tests are scripted providers. Their decisions and token counts are excluded from the hosted totals above.
