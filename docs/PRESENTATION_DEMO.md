# TrailerLab December 7 demonstration

## Prepare before presenting

1. Obtain your source manually. Start with [Tears of Steel on Blender Studio](https://studio.blender.org/projects/tears-of-steel/?asset=42), then check [Blender Studio's remix and attribution guidance](https://studio.blender.org/remixing/) for the assets you use.
2. Prepare a 30–90 second source excerpt and an optional WAV/MP3 soundtrack. A short source keeps the live demo predictable on a 16 GB Windows laptop.
3. Start the backend and frontend, confirm `/api/health`, and confirm the provider status card shows the configured vision, planning, transcription, and critique connection.
4. Keep one previously rendered 15–30 second version saved as a fallback. **Open saved project** brings back the versions for that project. **New project** opens an empty workspace in a separate tab. Bookmark a project URL to go back to its saved versions directly.

From the repository root, run `python -m uvicorn app.main:app --app-dir backend`. In a second terminal, run `npm --prefix frontend run dev` and open the local address printed by Vite. Check `http://localhost:8000/api/health` before starting the demo. The [README](../README.md) has dependency setup.

## Seven-minute live workflow

1. **Upload and inspect:** upload the source, wait for local shot detection, and show the real shot thumbnails.
2. **Analyze evidence:** choose automatic language detection, enable English translation if needed, then run speech and frame understanding.
3. **Brief:** select a 15–30 second target, mood, pacing, dialogue preference, subtitle mode, aspect ratio, and one of the variation directions.
4. **Plan:** generate the agent plan. Show the retrieved transcript, shot descriptions, explicit tool trace, evidence citations, and deterministic validation.
5. **Finish:** demonstrate an independent dialogue placement, subtitle mode, one title card, soundtrack ducking, and a cinematic or vertical export preset.
6. **Render:** render the MP4 and show objective duration, dimensions, loudness, beat, and validation results.
7. **Save and critique:** save the render as a named version, run **Critique render**, and show the contact sheet, deterministic output measurements, subjective observations, evidence references, token use, and accept/revise decision.
8. **Bounded revision:** if the critic requests revision, leave the limit at one and use **Critique and revise**. The workflow reuses the saved critique, keeps the original MP4, and switches to a revised candidate only when it passes validation and receives an accept decision.
9. **Compare:** generate, render, and save Baseline A and Baseline B separately. Keep the source, target duration, soundtrack, framing, and normalization settings the same as the agent run. Baseline B needs a soundtrack with detected beats. Tick **Compare** on the saved baselines, agent original, and revision, then click **Compare selected**. Optionally upload an official reference and leave unavailable mapping metrics blank.
10. **Export:** add optional human 1–5 ratings and download comparison JSON or CSV. Use **Download this version** on the selected trailer. To download its SRT, use **Resume saved edit** and select **Download SRT** under the main preview.

## Suggested brief

- Duration: 20 seconds
- Genre: cinematic science-fiction suspense
- Mood: urgent, mysterious, hopeful
- Pacing: crescendo
- Dialogue: selective dialogue
- Music sync: strong
- Subtitle mode: original or bilingual
- Direction: establish the world, introduce immediate danger, end on an unresolved visual hook, and do not invent identities or events.

## Presentation-safe claims

- Render measurements, shot boundaries, loudness, subtitle timing, and output files come from local FFmpeg/OpenCV analysis.
- Creative critique is a hosted model judgment and is labeled separately from measurements and human ratings.
- A higher model score alone does not select a revision. Revisions must validate and render successfully; the original valid artifact is preserved.
- Official references are comparison-only by default and are not supplied to planning or revision tools.
- Subject-aware tracking, generative video, voice cloning, and multi-agent orchestration are intentionally outside the frozen product scope.

## Fallback order

If time or connectivity is limited, show the saved render and comparison workspace first, then the cached transcript/shot evidence and agent trace. Baseline generation and all local rendering remain operational without hosted inference.

## Measurement limits

- Cut detection and black or static-frame checks are approximate. Inspect the contact sheet and the MP4 when they flag a concern. Title cards and configured fades are marked as intentional ranges.
- Dialogue retention counts complete lines mapped by the edit. Subtitle timing checks cue bounds against the rendered duration. These checks do not re-transcribe the mix or measure lip-sync or subtitle readability.
- Beat error compares detected output cuts to the soundtrack beat grid. Reference trailers lack source mappings and the source beat grid, so those fields are blank.
- The critic studies sampled images, mappings, and measured audio statistics. It does not listen to the full audio or watch continuous motion. Hosted review is synchronous, so keep the studio tab open until it finishes.

## CHARGE and Tears of Steel studio checks

1. Obtain the films and promotional files manually. For CHARGE, use the [Blender Studio premiere](https://studio.blender.org/blog/charge-premiere/) and the [studio's social teaser](https://studio.blender.org/projects/charge/?asset=6233). For Tears of Steel, use the [Blender Studio film](https://studio.blender.org/projects/tears-of-steel/?asset=42) and the [Project Mango teaser page with its HD MP4](https://mango.blender.org/production/tears-of-steel-teaser/). Use a local copy you can obtain from the publisher for reference upload. If the publisher provides playback only, watch it separately and leave its metrics blank. Follow [Blender Studio's attribution guidance](https://studio.blender.org/remixing/).
2. Prepare a 60–90 second excerpt for each source so hosted vision processes a manageable number of shots. Preview the excerpt first. For CHARGE, include contrasting quieter and faster shots. For Tears of Steel, include a complete conversation and visually distinct shots. For example, from a local MP4 use `ffmpeg -ss 00:00:00 -i "film.mp4" -t 75 -c:v libx264 -c:a aac "film-excerpt.mp4"`. Adjust the start after previewing.
3. Start the backend at `http://localhost:8000` and studio at the URL Vite prints. Upload one excerpt and a local soundtrack with detectable beats. Use the same soundtrack, 16:9 export, target duration, gain and normalization for every generated version of that film. Give versions a film-specific name.
4. For CHARGE, try **Action teaser**, 20 seconds, fast pacing, strong music sync and selective dialogue. Use a brief focused on visual escalation and an unresolved ending. If the excerpt has no meaningful speech, use music-only and leave subtitles off.
5. For Tears of Steel, try **Emotional character**, 25 seconds, crescendo, and preserve important dialogue. Set speech language to automatic, run **Inspect speech & frames**, and use original subtitles. Ask the planner to retain one complete utterance on the independent dialogue track. Inspect its source and output timestamps before rendering.
6. Generate the agent plan for each film and inspect its evidence trace. Render and save the result. Review the actual MP4 first, then run **Critique render**. Run **Critique and revise** with the limit at one only if the decision is revise. Compare any revised MP4 with the original and read the selection rationale.
7. Generate, render, and save Baselines A and B. Upload the matching local promotional MP4 through **Upload official reference** in **Saved trailer versions**. Select only the rows for that film, click **Compare selected**, then export JSON or CSV. Compare opening hook, pacing, coherence and spoilers using the manual ratings. The official teasers can have different runtimes. Report duration alongside shot count and leave source-dependent reference metrics blank.
8. Download the selected MP4. Refresh the studio and use **Resume saved edit** to check that its source, edit, and render reload. Repeat for the second film.
