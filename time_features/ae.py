"""
AE = amplitude envelope

AE is max amplitude value of all samples in the frame

"""
#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt


def amplitude_envelope(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
    return np.max(np.abs(frames), axis=0)


def main() -> int:
    p = argparse.ArgumentParser(description="Compute and plot amplitude envelope (max |frame|) of a WAV file.")
    p.add_argument("wav", help="Path to input .wav file")
    p.add_argument("--sr", type=int, default=None, help="Target sample rate (default: keep original)")
    p.add_argument("--frame-length", type=int, default=2048, help="Frame length in samples (default: 2048)")
    p.add_argument("--hop-length", type=int, default=512, help="Hop length in samples (default: 512)")
    p.add_argument("--max-seconds", type=float, default=None, help="Analyze/plot only first N seconds")
    p.add_argument("--no-wave", action="store_true", help="Do not plot waveform (only envelope)")
    args = p.parse_args()

    if not os.path.isfile(args.wav):
        print(f"error: file not found: {args.wav}", file=sys.stderr)
        return 1
    if args.frame_length <= 0 or args.hop_length <= 0:
        print("error: frame-length and hop-length must be > 0", file=sys.stderr)
        return 1
    if args.frame_length < args.hop_length:
        print("error: frame-length must be >= hop-length", file=sys.stderr)
        return 1

    y, sr = librosa.load(args.wav, sr=args.sr, mono=True)

    if args.max_seconds is not None and args.max_seconds > 0:
        y = y[: int(args.max_seconds * sr)]

    env = amplitude_envelope(y, frame_length=args.frame_length, hop_length=args.hop_length)
    t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=args.hop_length)

    # Scale envelope so it overlays waveform nicely (same amplitude range)
    env_scaled = env / (env.max() + 1e-12) * np.max(np.abs(y) + 1e-12)

    plt.figure(figsize=(10, 3))
    if not args.no_wave:
        librosa.display.waveshow(y, sr=sr, alpha=0.5)

    plt.plot(t, env_scaled, linewidth=2)
    plt.title("Amplitude envelope (max |frame|)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
