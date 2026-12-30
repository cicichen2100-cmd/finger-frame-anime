#!/usr/bin/env python3
"""Suggest conservative 30 fps timing corrections for the two gesture clips."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

MOTION = Path(__file__).resolve().parents[1] / "assets" / "motion.mp4"
LAGS = np.arange(-12, 13)


def ffmpeg():
    exe = os.getenv("FFMPEG") or os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("Set FFMPEG to the FFmpeg executable.")


def motion(path):
    """Compare changes on each side of the face, ignoring texture and colour."""
    source = [ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path.resolve(strict=True))]
    meta = subprocess.run(source, capture_output=True).stderr
    stamp = re.search(rb"Duration: 00:00:([\d.]+)", meta)
    if not stamp or not 14.8 <= float(stamp[1]) <= 15.2:
        raise ValueError(f"{path}: expected a 15 second clip")
    # Use the same time base and rate as compose.py before sampling offsets.
    filt = f"setpts=(PTS-STARTPTS)*{15/float(stamp[1]):.10f},fps=30,scale=96:54:flags=area,format=gray"
    data = subprocess.run(source + [
        "-v", "error", "-map", "0:v:0", "-vf", filt, "-frames:v", "450", "-f", "rawvideo", "-"
    ], check=True, stdout=subprocess.PIPE).stdout
    frames = np.frombuffer(data, np.uint8).reshape(-1, 54, 96)
    if len(frames) < 449:
        raise ValueError(f"{path}: incomplete video")
    delta = np.abs(np.diff(frames.astype(np.float32), axis=0))
    tiles = delta.reshape(len(delta), 3, 18, 6, 16).mean(axis=(2, 4))
    return np.sqrt(tiles[:, :, [0, 1, 4, 5]]).reshape(len(delta), -1)


def normalize(x):
    x = x - x.mean(axis=0)
    return x / np.maximum(np.linalg.norm(x, axis=0), 1e-6)


def estimate(ref, clip, label):
    # Use the same inner frames at all lags so a cut at an endpoint cannot win.
    frames = np.arange(12, min(len(ref), len(clip)) - 12)
    a = normalize(ref[frames])
    scores = np.array([(a * normalize(clip[frames + k])).sum(axis=0).mean() for k in LAGS])
    i = int(scores.argmax())
    lag = int(LAGS[i])
    margin = scores[i] - scores[np.abs(LAGS - lag) > 2].max()
    good = scores[i] >= 0.38 and margin >= 0.05 and abs(lag) < 12
    action = f"sample input at t{lag:+d} frames" if good else "uncertain; keep original timing"
    print(f"{label}: correlation={scores[i]:.3f}, peak margin={margin:.3f}, {action}")
    return lag if good else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("real", "anime", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    ref = motion(MOTION)
    a = estimate(ref, motion(args.real), "A")
    b = estimate(ref, motion(args.anime), "B")
    # Ease to zero offset at both ends, preserving all three timelines' endpoints.
    keys = [[0, 0, 0], [30, 30+a, 30+b], [419, 419+a, 419+b], [449, 449, 449]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"sync": keys}, f)
    print("Review both hands and the frame boundaries before using this proposal.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
