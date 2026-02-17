#!/usr/bin/env python3
import argparse
import os
import sys

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def plot_spectrogram(path: str, kind: str, n_fft: int, hop_length: int, n_mels: int) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    y, sr = librosa.load(path, sr=None, mono=True)

    plt.figure(figsize=(10, 4))

    if kind == "mel":
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
        S_db = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel")
        plt.title(f"Log-Mel Spectrogram ({n_mels} mels)")
    else:  # stft
        D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window="hann")
        S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
        librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz")
        plt.title("STFT Spectrogram (dB)")

    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.show()


def main() -> int:
    p = argparse.ArgumentParser(description="Plot spectrogram of a WAV file using librosa.")
    p.add_argument("wav", help="Path to input .wav file")
    p.add_argument("--kind", choices=["mel", "stft"], default="mel", help="Spectrogram type (default: mel)")
    p.add_argument("--n-fft", type=int, default=2048, help="FFT size (default: 2048)")
    p.add_argument("--hop-length", type=int, default=512, help="Hop length (default: 512)")
    p.add_argument("--n-mels", type=int, default=128, help="Number of mel bands (default: 128; mel only)")
    args = p.parse_args()

    try:
        plot_spectrogram(args.wav, args.kind, args.n_fft, args.hop_length, args.n_mels)
        return 0
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
