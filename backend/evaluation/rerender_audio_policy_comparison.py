import argparse
import json
import shutil
import sqlite3
import time
import urllib.request
from pathlib import Path


def request_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--soundtrack-id", required=True)
    parser.add_argument("--previous-plan", type=Path, required=True)
    parser.add_argument("--updated-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    db = sqlite3.connect(args.database)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT strategy, edl_json FROM edit_decision_lists WHERE asset_id = ? ORDER BY created_at DESC",
        (args.asset_id,),
    ).fetchall()
    edls = {}
    for row in rows:
        edls.setdefault(row["strategy"], json.loads(row["edl_json"]))
    previous = json.loads(args.previous_plan.read_text(encoding="utf-8-sig"))
    updated = json.loads(args.updated_plan.read_text(encoding="utf-8-sig"))
    plans = {
        "baseline_a": edls["baseline_a"]["clips"],
        "baseline_b": edls["baseline_b"]["clips"],
        "previous_agent": previous["clips"],
        "updated_agent": updated["clips"],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name, clips in plans.items():
        strategy = name if name.startswith("baseline_") else "agent"
        payload = {
            "asset_id": args.asset_id,
            "clips": clips,
            "aspect_ratio": "16:9",
            "soundtrack_id": args.soundtrack_id,
            "preserve_source_audio": True,
            "soundtrack_volume": 0.4,
            "audio_mix_mode": "dialogue_ducking",
            "ducked_soundtrack_volume": 0.1,
            "normalize_loudness": True,
            "target_loudness_lufs": -16,
            "dialogue_preference": None,
            "strategy": strategy,
        }
        job = request_json(f"{args.base_url}/api/jobs/timeline-render", payload)
        states = [job["state"]]
        while job["state"] not in {"complete", "failed"}:
            time.sleep(0.25)
            job = request_json(f"{args.base_url}/api/jobs/{job['id']}")
            if states[-1] != job["state"]:
                states.append(job["state"])
        if job["state"] != "complete":
            raise RuntimeError(f"{name} render failed: {job.get('error')}")
        result = job["result"]
        source = args.data_dir / result["output_url"].removeprefix("/media/")
        destination = args.output_dir / f"{name}.mp4"
        shutil.copy2(source, destination)
        metrics = result["metrics"]
        records.append({
            "strategy": name,
            "states": " -> ".join(states),
            "render_status": result["status"],
            "validation": result["validation"]["passed"],
            "duration_error": metrics["output_duration_error_seconds"],
            "violations": metrics["timeline_constraint_violations"],
            "beat_error": metrics["cut_to_beat_alignment_error_seconds"],
            "loudness": metrics["integrated_loudness_lufs"],
            "loudness_error": metrics["loudness_target_error_lu"],
            "ducking_ranges": metrics["dialogue_ducking_ranges"],
            "render_latency": metrics["processing_latency_seconds"],
            "output_file": str(destination),
            "bytes": destination.stat().st_size,
            "audio_sample_rate_hz": next(
                (
                    stream.get("sample_rate")
                    for stream in result["output_metadata"]["streams"]
                    if stream["codec_type"] == "audio"
                ),
                None,
            ),
        })
    (args.output_dir / "render_metrics.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
