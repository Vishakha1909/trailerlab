# Hosting TrailerLab

The Docker image serves the studio and its API on the same origin and includes FFmpeg. Run one service instance because it uses a local SQLite database and a worker pool. Mount a persistent volume at `/data` to keep saved projects, uploaded files, and MP4s across deploys.

## Service settings

- Build with the repository-root `Dockerfile`.
- Use `/api/health` as the health check. The container listens on `PORT`, or 8000 if unset.
- Set `STUDIO_PASSWORD` as a secret and sign in as `trailerlab`. Host behind HTTPS.
- Optionally set `MODEL_API_KEY` and `TRANSCRIPTION_API_KEY` as hosting secrets. Without provider credentials, the deterministic baselines and local rendering are available.
- Mount storage writable by the `trailerlab` user at `/data`. On a service without persistent storage, projects survive only while the instance and its filesystem do.

The root URL opens the full studio after sign-in. Existing `/studio/` links still work. The saved replay remains available without sign-in at `/demo/`. Its HTML, trace, and two playback previews ship with the frontend. Editing, generation, and workspace media require studio credentials.

Verify a short upload, shot analysis, a baseline render, MP4 playback and download. After a restart, reopen the project URL and check the saved render if a persistent volume is configured.
