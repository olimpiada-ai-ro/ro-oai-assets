"""Recognise doorbells on a CPU. Run: python intervals.py data submission.csv
Install: pip install scipy numpy pandas scikit-learn
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfft2, irfft2
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# From 175 Hz up to 1397 Hz in semitone steps. Each frame is 80 ms long.
FREQ = 440 * 2 ** (np.arange(-16, 21) / 12)
BINS = np.rint(FREQ * 1024 / 8000).astype(int)


def intervals(notes):
    # For each time lag and pitch change, multiply the two matching
    # regions of the spectrogram and add up the products. The FFT
    # computes all such sums at once. Zero padding prevents wraparound.
    spectrum = rfft2(notes, s=(360, 54))
    votes = irfft2(abs(spectrum) ** 2, s=(360, 54))
    # Small tempo changes matter more for pairs of notes far apart.
    # Average delays within 40 ms at first, then 100 ms.
    selected = votes[:, np.arange(-14, 15)]
    near = selected[6:46].reshape(20, 2, 29).mean(axis=1)
    far = selected[46:106].reshape(12, 5, 29).mean(axis=1)
    return (np.vstack([near, far]) / max(votes[0, 0], 1e-8)).ravel()


def describe(path):
    rate, samples = wavfile.read(path)
    assert rate == 8000
    wave = samples.astype(np.float32) - 128
    frames = np.lib.stride_tricks.sliding_window_view(wave, 640)[::160]
    amplitude = abs(rfft(frames * np.hanning(640), n=1024))[:, BINS]
    noise = 2 * np.median(amplitude, axis=1, keepdims=True) + 0.005 * amplitude.max()
    notes = np.sqrt(np.maximum(0, amplitude - noise))
    # A new note can start while an earlier one is still ringing.
    attacks = np.maximum(0, notes[3:] - notes[:-3])
    return np.concatenate([intervals(notes), intervals(attacks)])


@threadpool_limits.wrap(limits=1)
def main(dataset_path, output_path):
    root = Path(dataset_path)
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=831)
    fit, valid = next(splitter.split(train, groups=train.hall))
    x = np.stack([describe(root / f) for f in train.file])
    y = train[[f"b{i}" for i in range(1, 9)]].to_numpy()
    x_test = np.stack([describe(root / f) for f in test.file])
    scores = np.zeros_like(y[valid], dtype=float)
    out = test[["id"]].copy()

    # Fit the scaler on the training halls only. Shrink the features by
    # a factor of ten to increase the effect of the model's L2 penalty.
    scaler = StandardScaler().fit(x[fit])
    x = scaler.transform(x) / 10
    x_test = scaler.transform(x_test) / 10
    for i in range(8):
        model = LogisticRegression(max_iter=500).fit(x[fit], y[fit, i])
        scores[:, i] = model.predict_proba(x[valid])[:, 1]
        out[f"p{i+1}"] = model.predict_proba(x_test)[:, 1]

    print("Validation mAP:", average_precision_score(y[valid], scores))
    out.to_csv(output_path, index=False)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=here / "dataset")
    parser.add_argument("output", nargs="?", type=Path, default=here / "submission.csv")
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    main(args.data, args.output)
