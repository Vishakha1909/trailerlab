# Baseline evaluation

`run_baseline_evaluation.py` generates its own 12-second H.264/AAC video and 120 BPM WAV click track, detects shots and musical events, builds both deterministic EDLs, renders both through the real multi-clip FFmpeg path, and records objective measurements in `baseline_results.json`.

Run from the repository root:

```powershell
$env:PYTHONPATH = "backend"
python backend\evaluation\run_baseline_evaluation.py
```

Set `FFMPEG_BINARY` and `FFPROBE_BINARY` first if the executables are not on `PATH`. Latency varies by hardware and current system load; the checked-in results are one observed run, not a performance guarantee.
