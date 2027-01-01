"""End-to-end test using the unannotated sample. No Python packages are needed."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(rows):
    require(len(rows) == 180, "decoder or two-request queue dropped frames")
    observed = confirmed = comparisons = 0
    for i, row in enumerate(rows):
        t = row["t_s"]
        require(row["frame"] == i and abs(t - i / 30) < 1e-6, "frame or timestamp mismatch")
        for plate in row["detections"]:
            require(len(plate["refined"]) == len(plate["raw"]) == 10, "invalid point layout")
            for pose in plate["poses"]:
                ids = pose["ids"]
                require(4 <= len(set(ids)) <= 10 and pose["t_mm"][2] > 0, "invalid pose")
                require(all(plate["refined"][k][2] >= 0.5 for k in ids), "unusable point in pose")
        observed += any(
            p["color"] == 1 and p["number"] == 3 and p["poses"] for p in row["detections"]
        )
        for track in row["tracks"]:
            if not track["confirmed"]:
                require(track["future"] is None, "premature output")
                continue
            future = track["future"]
            require(abs(future["t_s"] - t - 0.1) < 1e-6, "wrong forecast time")
            require(len(future["plates"]) == len(track["now"]["plates"]) == 4, "missing face")
            distances = [
                sum((x - y) ** 2 for x, y in zip(p["center_m"], (0, 0, 0.9)))
                for p in future["plates"]
            ]
            require(track["nearest"] == distances.index(min(distances)), "wrong future face")
            if (track["color"], track["number"]) != (1, 3):
                continue
            confirmed += 1
            arrival = track["arrival"]
            if not arrival or arrival["rms_px"] is None:
                continue
            origin = arrival["from_frame"]
            require(origin == i - 3, "arrival is not a previous 100 ms prediction")
            old = next(
                x for x in rows[origin]["tracks"]
                if (x["color"], x["number"], x["generation"]) == (1, 3, track["generation"])
            )
            require(old["nearest"] == arrival["slot"], "arrival changed the predicted face")
            require(track["sources"][arrival["slot"]] >= 0, "no matching observation")
            require(math.isfinite(arrival["rms_px"]), "invalid comparison")
            comparisons += 1
    # These are broad smoke-test margins, not thresholds applied to the detector.
    require(observed >= 160 and confirmed >= 150 and comparisons >= 120, "sample tracking regressed")
    print(f"Blue 3: {observed} with pose, {confirmed} confirmed, {comparisons} comparisons")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "events.jsonl"
        video = Path(folder) / "demo.mp4"
        subprocess.run([sys.argv[1], "--jsonl", str(output), "--output", str(video)], check=True)
        require(video.stat().st_size > 1024, "empty movie")
        check([json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()])
