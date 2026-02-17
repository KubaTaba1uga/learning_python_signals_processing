#!/usr/bin/env python3
import argparse
import os
import sys

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def plot_waveform(path: str, sr: int | None, mono: bool, max_seconds: float | None) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    y, sr_loaded = librosa.load(path, sr=sr, mono=mono)
    sr_use = sr_loaded

    if max_seconds is not None and max_seconds > 0:
        max_samples = int(max_seconds * sr_use)
        y = y[:max_samples]

    plt.figure(figsize=(10, 3))

    # y can be (n,) if mono, or (channels, n) if mono=False
    librosa.display.waveshow(y, sr=sr_use)

    title = "Waveform"
    title += f" (sr={sr_use} Hz"
    if max_seconds is not None and max_seconds > 0:
        title += f", first {max_seconds:g}s"
    title += ")"
    plt.title(title)

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


def main() -> int:
    p = argparse.ArgumentParser(description="Plot waveform (time-domain) visualization of an audio file using librosa.")
    p.add_argument("wav", help="Path to input .wav file")
    p.add_argument("--sr", type=int, default=None, help="Target sample rate (default: keep original)")
    p.add_argument("--stereo", action="store_true", help="Keep stereo (default: convert to mono)")
    p.add_argument("--max-seconds", type=float, default=None, help="Plot only first N seconds")
    args = p.parse_args()

    try:
        plot_waveform(args.wav, sr=args.sr, mono=not args.stereo, max_seconds=args.max_seconds)
        return 0
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
