"""Recognise overlapping doorbells in five-second recordings.

Install: pip install numpy scipy pandas scikit-learn torch
Run: python doorbells.py data submission.csv
The data folder should contain train.csv, test.csv and audio/.
For a quick check, add --epochs 1. For the full run, a GPU helps.
"""
import argparse
from pathlib import Path
import math
import time
import sys

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn
import torch.nn.functional as F

RATE = 8000
WINDOW, HOP = 1024, 250
OCTAVE = 24  # Two rows per semitone
BANDS = 4 * OCTAVE
TAPER = np.hanning(WINDOW).astype(np.float32)


def make_filters():
    # The gap between 250 and 500 Hz should look as wide as 500 to 1000 Hz.
    hz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    pitch = OCTAVE * np.log2(np.maximum(1, hz) / 125)
    rows = np.arange(BANDS + OCTAVE)[:, None]
    # Share the energy of each Fourier bin between its two nearest rows.
    weights = np.maximum(0, 1 - abs(rows - pitch))
    return csr_matrix(weights.astype(np.float32))


FILTERS = make_filters()


def spectrogram(path):
    rate, samples = wavfile.read(path)
    assert rate == RATE and samples.dtype == np.uint8 and samples.shape == (40000,)
    wave = samples.astype(np.float32) - 128
    wave -= wave.mean()

    # Each row of frames holds 128 ms of audio. Adjacent rows overlap.
    padded = np.pad(wave, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[:-1:HOP]
    power = np.abs(rfft(frames * TAPER)) ** 2
    energy = FILTERS @ power.T
    db = 10 * np.log10(np.maximum(energy / max(energy.max(), 1e-8), 1e-7))
    db = db.clip(-43, 0)

    # Keep a quiet chime visible next to a loud one. The second channel
    # subtracts persistent noise. The third looks for the octave harmonic.
    base = db[:BANDS]
    detail = base - base.mean(axis=1, keepdims=True)
    harmonic = db[OCTAVE:]
    return np.stack([(base + 35) / 16, detail / 13, (harmonic + 35) / 16])


def load(root, table, device):
    images = np.empty((len(table), 3, BANDS, 160), dtype=np.float32)
    for i, file in enumerate(table.file):
        images[i] = spectrogram(root / file)
    return torch.from_numpy(images).to(device)


def conv(inputs, outputs, stride=1, size=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, size, stride, size // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class BellNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(3, 24, size=5), conv(24, 32, stride=2), conv(32, 48),
            conv(48, 64, stride=2), Residual(64),
            conv(64, 112, stride=2), Residual(112), Residual(112),
            conv(112, 160), Residual(160),
        )
        self.head = nn.Sequential(nn.BatchNorm1d(320), nn.Dropout(0.15), nn.Linear(320, 8))

    def forward(self, x):
        features = self.encoder(x.contiguous(memory_format=torch.channels_last)).flatten(2)
        # A short, clear sound can give a large maximum but a small mean.
        pooled = torch.cat([features.mean(2), features.amax(2)], dim=1)
        return self.head(pooled)


def transform(x, view=None):
    # The grid tells us where to read each pixel in the original image.
    if view == (0, 1):
        return x
    if view is None:
        r = 2 * torch.rand((5, len(x)), device=x.device) - 1
        speed, time_shift, pitch_shift = 1 + 0.056 * r[0], 0.045 * r[1], 0.105 * r[2]
        x = x * (1 + 0.12 * r[3, :, None, None, None]) + 0.09 * r[4, :, None, None, None]
    else:
        rows, factor = view
        speed = torch.full((len(x),), float(factor), device=x.device)
        time_shift = torch.zeros_like(speed)
        pitch_shift = torch.full_like(speed, 2 * rows / BANDS)

    zeros = torch.zeros_like(speed)
    matrix = torch.stack([speed, zeros, time_shift, zeros, zeros + 1, pitch_shift], dim=1)
    grid = F.affine_grid(matrix.reshape(-1, 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def predict(net, x, views=((0, 1),)):
    net.eval()
    scores = []
    for batch in x.split(64):
        logits = torch.stack([net(transform(batch, v)) for v in views]).mean(0)
        scores.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(scores)


def train_model(x, y, x_valid, y_valid, epochs):
    net = BellNet().to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    loss_fn = nn.BCEWithLogitsLoss()
    best_map = -1
    start = time.monotonic()
    for epoch in range(epochs):
        net.train()
        batches = torch.randperm(len(x), device=x.device).split(64)
        for i, ids in enumerate(batches):
            # Start gently, then lower the learning rate as training progresses.
            step = epoch + i / len(batches)
            warmup = min(1, 0.2 + step)
            decay = math.cos(0.5 * math.pi * step / epochs) ** 2
            opt.param_groups[0]["lr"] = 0.002 * warmup * (0.04 + 0.96 * decay)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(transform(x[ids])), y[ids])
            loss.backward()
            opt.step()

        score = average_precision_score(y_valid, predict(net, x_valid), average="macro")
        print(f"Epoch {epoch+1:2d}  validation mAP {score:.5f}  {time.monotonic()-start:.1f}s")
        if score > best_map:
            best_map = score
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    return net


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(dataset_path, output_path, epochs=30, device=None):
    torch.manual_seed(127)
    torch.set_num_threads(4)
    root = Path(dataset_path)
    device = device or default_device()
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    labels = train[[f"b{i}" for i in range(1, 9)]].to_numpy(dtype=np.float32)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=831)
    fit, valid = next(splitter.split(train, groups=train.hall))
    assert set(train.hall.iloc[fit]).isdisjoint(train.hall.iloc[valid])
    print(f"Device {device}, {len(fit)} training clips, {len(valid)} validation clips")
    x = load(root, train.iloc[fit], device)
    y = torch.from_numpy(labels[fit]).to(device)
    xv = load(root, train.iloc[valid], device)
    yv = labels[valid]
    net = train_model(x, y, xv, yv, epochs)

    # Average the logits for five slightly different versions of each clip.
    views = [(0, 1), (-3, 1), (3, 1), (-1, 0.96), (1, 1.04)]
    val = predict(net, xv, views)
    print("Five views, mAP:", average_precision_score(yv, val))
    print("After thresholding at 0.5:", average_precision_score(yv, val >= 0.5))
    print("AP per chime:", average_precision_score(yv, val, average=None))
    for n in (1, 2, 3):
        mask = yv.sum(axis=1) == n
        print(f"{n} bells, {mask.sum()} clips, mAP:", average_precision_score(yv[mask], val[mask]))

    pred = predict(net, load(root, test, device), views)
    assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()
    output = pd.DataFrame(pred, columns=[f"p{i}" for i in range(1, 9)])
    output.insert(0, "id", test.id)
    output.to_csv(output_path, index=False, float_format="%.10g")
    print(f"Wrote {len(output)} rows to {output_path}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=here / "dataset")
    parser.add_argument("output", nargs="?", type=Path, default=here / "submission.csv")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=30)
    # Colab's runpy inherits the notebook kernel's command line.
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    main(args.data, args.output, args.epochs, args.device)
