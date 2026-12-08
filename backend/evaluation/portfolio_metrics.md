# Portfolio measurements

Collected on December 8, 2026 from the local TrailerLab project database and existing MP4 and SRT artifacts.

| Measure | Result |
| --- | --- |
| Distinct saved MP4s with passing validation and a file on disk | 14, excluding imported references |
| Saved exports with SRT sidecars | 3 |
| Observed render time divided by output runtime | 2.20–10.34×, median 6.27× |
| Tears of Steel original export | 25.000 s runtime, 118.184 s render time |
| Tears of Steel source import and shot-analysis run used for that export | 12:14.215 runtime, 314.921 s local analysis, 80 indexed shots |
| Tears of Steel first retained dialogue and first subtitle cue | Both start at 2.250 s in the original 25-second export |

Render timings exclude source analysis, planning and critique. The shot analyzer scanned the full input for cuts and retained the first 80 shot candidates. The retained index for the Tears of Steel input ended at source time 371.625 s.

For the Tears of Steel timing check, FFmpeg decoded both the source audio and the exported MP4 mix to mono at 8 kHz. The retained source range was 30.000–34.000 s. The measurement excluded 0.250 s at each end of the source template, searched for its best normalized cross-correlation match within ±0.500 s of expected placement, and subtracted the trim margin before comparing with the first cue in the actual SRT file. The match scored 0.9882, with 0.0 ms observed cue-start offset on this utterance. This checks mix placement against the SRT, not perceptual lip sync or timing on other exports.

The [finishing verification record](phase4b_4d_results.json) separately documents five passing real-FFmpeg finishing tests, including burned bilingual subtitles, a title, an overlay and an anchored vertical crop. The studio also supports 16:9, 9:16 and 1:1 MP4 output.
