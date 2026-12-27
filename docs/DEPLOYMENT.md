# Hosting TrailerLab

The Docker image serves the studio and its API on the same origin and includes FFmpeg. Run one service instance because it uses a local SQLite database and a worker pool. Mount a persistent volume at `/data` to keep saved projects, uploaded files, and MP4s across deploys.

## Service settings

- Build with the repository-root `Dockerfile`.
- Use `/api/health` as the health check. The container listens on `PORT`, or 8000 if unset.
- The Docker deployment offers a public editing studio with hosted AI inference disabled. Baselines, manual editing and local rendering are available without credentials.
- For a private hosted AI studio, set `STUDIO_AUTH_ENABLED=true`, `REQUIRE_STUDIO_PASSWORD=true`, `STUDIO_PASSWORD` as a secret, and `HOSTED_INFERENCE_ENABLED=true`. Sign in as `trailerlab`. Configure `MODEL_API_KEY` and `TRANSCRIPTION_API_KEY` as hosting secrets. Host behind HTTPS.
- Mount storage writable by the `trailerlab` user at `/data`. On a service without persistent storage, projects survive only while the instance and its filesystem do.

The root URL opens the full studio, and existing `/studio/` links still work. The saved AI replay is available at `/demo/`. Use a separate private deployment for sensitive projects because workspace media and editing APIs are accessible when studio authentication is disabled.

Verify a short upload, shot analysis, a baseline render, MP4 playback and download. After a restart, reopen the project URL and check the saved render if a persistent volume is configured.
