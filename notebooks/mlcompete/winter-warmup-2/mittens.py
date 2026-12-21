"""Match the mittens in each tray.

Install: pip install numpy pandas opencv-python-headless scipy torch
Run: python mittens.py data submission.csv
The data folder must contain train.csv, test.csv and images/.
For a quick check, add --epochs 1. For the full run, a GPU helps.
"""
from pathlib import Path
import math
import argparse
from itertools import permutations
import time
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import softmax


def templates():
    """Approximate the outline seen in the training photos."""
    # A rounded top, palm, cuff and thumb. There is no need to draw the knit.
    mask = np.zeros((96, 96), np.float32)
    cv2.circle(mask, (45, 27), 16, 1, -1)
    cv2.rectangle(mask, (29, 27), (61, 69), 1, -1)
    cv2.rectangle(mask, (31, 69), (59, 82), 1, -1)
    cv2.line(mask, (58, 55), (69, 39), 1, 12)
    out = []
    for angle in range(-48, 49, 8):
        for scale in np.linspace(0.7, 1.2, 6):
            matrix = cv2.getRotationMatrix2D((48, 48), angle, scale)
            tilted = cv2.warpAffine(mask, matrix, (96, 96))
            small = cv2.resize(tilted, (24, 24), interpolation=cv2.INTER_AREA)
            out.append((small, angle, scale))
    return out


TEMPLATES = templates()


def align(image):
    """Estimate the pose on a small image, then straighten the original once."""
    # Knitting has more fine detail than the background. Subtract a blurred
    # copy to bring out the stitches. Keep this detail as a fourth channel.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (7, 7), 1.6)
    texture = cv2.resize(abs(detail), (24, 24), interpolation=cv2.INTER_AREA)

    # Smooth patches of wool may have little texture. Give pixels far from
    # the border colour some credit too, except for bright spots of snow.
    small = cv2.resize(image, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    border = np.vstack([small[0], small[-1], small[:, 0], small[:, -1]])
    background = np.median(border, axis=0)
    colour = np.clip(np.linalg.norm(small - background, axis=2) / 100, 0, 1)
    colour *= np.clip((255 - small.min(axis=2)) / 60, 0, 1)
    foreground = 0.5 * colour + np.clip((texture - 1) / 10, 0, 1)

    # The padding lets the template slide up to four pixels in any direction.
    padded = np.pad(foreground, 4)
    best = -np.inf
    for template, angle, scale in TEMPLATES:
        scores = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best:
            best = score
            # One pixel in the small image corresponds to four in the original.
            cx, cy = 48 + (x - 4) * 4, 48 + (y - 4) * 4
            matrix = cv2.getRotationMatrix2D((cx, cy), -angle, 1 / scale)
            matrix[:, 2] += [32 - cx, 40 - cy]

    extra = np.clip(128 + 3 * detail, 0, 255).astype(np.uint8)
    return cv2.warpAffine(np.dstack([image, extra]), matrix, (64, 80),
                          borderMode=cv2.BORDER_REPLICATE)


def load(root, name, device):
    df = pd.read_csv(root / f"{name}.csv", dtype={"id": str})
    paths, labels, ids = [], [], []
    columns = [f"right_{i+1}" for i in range(8)]
    for _, tray in df.groupby("tray", sort=False):
        assert len(tray) == 8 and tray[columns].nunique().eq(1).all()
        paths.extend(tray.left)
        paths.extend(tray[columns].iloc[0].to_list())
        ids.extend(tray.id)
        if name == "train":
            y = tray.match.to_numpy(dtype=np.int64) - 1
            assert np.array_equal(np.sort(y), np.arange(8))
            labels.append(y)
    # Mirror the right mittens so the same pattern faces the same way.
    x = np.empty((len(paths), 80, 64, 4), np.uint8)
    for k, file in enumerate(paths):
        image = cv2.imread(str(root / file))
        if image is None:
            raise OSError(file)
        x[k] = align(image if k % 16 < 8 else image[:, ::-1])
    # Each tray is stored as the eight left photos, then the eight right photos.
    x = torch.from_numpy(x).to(device).reshape(-1, 16, 80, 64, 4)
    return x, np.array(labels), ids


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        prev = 4
        for width, stride in [(32, 2), (48, 2), (48, 1), (80, 2), (80, 1),
                              (128, 2), (128, 1), (160, 2), (160, 1)]:
            layers.extend([nn.Conv2d(prev, width, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU()])
            prev = width
        self.backbone = nn.Sequential(*layers)
        # Keep some positional information, especially at the cuff.
        self.spatial = nn.Sequential(nn.Flatten(), nn.Linear(160 * 3 * 2, 160, bias=False),
                                     nn.BatchNorm1d(160))
        self.pool = nn.BatchNorm1d(160)

    def forward(self, x):
        x = self.backbone(x)
        local = self.spatial(x)
        global_features = self.pool(x.mean((2, 3)))
        return F.normalize(torch.cat([local, global_features], dim=1), dim=1)


def objective(z, gt):
    left, right = z.reshape(-1, 2, 8, z.shape[-1]).unbind(dim=1)
    # Each row has one correct right mitten. The inverse permutation
    # gives the correct left mitten for each column.
    local = left @ right.transpose(1, 2) * 18
    rev = gt.argsort(dim=1)
    row = F.cross_entropy(local.flatten(0, 1), gt.flatten())
    col = F.cross_entropy(local.transpose(1, 2).reshape(-1, 8), rev.flatten())
    # Other trays provide plenty of negatives early in training.
    batch = left.flatten(0, 1) @ right.flatten(0, 1).T * 18
    offset = 8 * torch.arange(len(gt), device=gt.device).view(-1, 1)
    broad = (F.cross_entropy(batch, (gt + offset).flatten()) +
             F.cross_entropy(batch.T, (rev + offset).flatten()))
    return (0.7 * (row + col) + 0.3 * broad) * 0.5


def transform(x, angle=None):
    # During training, vary the pose and the light independently per image.
    x = x.flatten(0, 1).permute(0, 3, 1, 2).float() / 64 - 2
    if angle == 0:
        return x
    n = len(x)
    if angle is None:
        params = torch.rand(n, 9, device=x.device) * 2 - 1
        a, scale = params[:, 0] * 0.13, 1 + params[:, 1] * 0.06
        dx, dy = params[:, 2] * 0.06, params[:, 3] * 0.06
        x = x * (1 + params[:, 4:5, None, None] * 0.10)
        # Add brightness and colour shifts to the three colour channels only.
        x[:, :3] += params[:, 5:6, None, None] * 0.12 + params[:, 6:, None, None] * 0.055
    else:
        a = torch.full((n,), math.radians(angle), device=x.device)
        scale = 1.0
        dx = dy = torch.zeros_like(a)
    c, s = torch.cos(a) * scale, torch.sin(a) * scale
    # affine_grid uses normalized coordinates, so correct for the crop shape.
    ratio = x.size(2) / x.size(3)
    matrix = torch.stack([c, -s * ratio, dx, s / ratio, c, dy], dim=1).view(-1, 2, 3)
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def predict(net, x, angles=(0,)):
    net.eval()
    out = []
    for batch in x.split(16):
        z = F.normalize(sum(net(transform(batch, a)) for a in angles), dim=1)
        left, right = z.reshape(-1, 2, 8, z.shape[-1]).unbind(dim=1)
        out.append((left @ right.transpose(1, 2)).cpu().numpy())
    return np.concatenate(out).astype(float)


def brier_points(p, y):
    brier = ((p - np.eye(8)[y]) ** 2).sum(axis=2).mean()
    return 100 * max(0, 1 - brier / 0.875)


def all_matchings():
    """Each row is one allowed 8 by 8 pairing matrix flattened to 64 numbers."""
    choices = np.array(list(permutations(range(8))))
    return np.eye(8)[choices].reshape(len(choices), 64)


def probabilities(similarity, beta, pairings):
    """Average all complete pairings, weighting a pairing by exp(beta * its score)."""
    # Dotting a tray with a 0/1 pairing matrix adds exactly eight similarities.
    totals = similarity.reshape(-1, 64) @ pairings.T
    weights = softmax(beta * totals, axis=1)
    # P[i,j] is the sum of the weights of pairings that use (i,j).
    return (weights @ pairings).reshape(-1, 8, 8)


def calibrate(similarity, labels, pairings):
    # Optimize the actual contest score on held-out trays.
    # A larger beta puts more weight on close matches.
    grid = np.geomspace(4, 128, 21)
    best = -1
    for beta in grid:
        p = probabilities(similarity, beta, pairings)
        points = brier_points(p, labels)
        if points > best:
            best, chosen = points, beta
    return chosen


def evaluate_and_write(single, valid, labels, test, ids, dest):
    pairings = all_matchings()
    beta = calibrate(valid, labels, pairings)
    print(f"Inverse temperature chosen on validation trays: {beta:.2f}")
    variants = [
        ("One view, row softmax", softmax(18 * single, axis=2)),
        ("Three views, row softmax", softmax(18 * valid, axis=2)),
        ("Three views, all pairings", probabilities(valid, 18, pairings)),
        ("Three views, calibrated pairings", probabilities(valid, beta, pairings)),
    ]
    for name, p in variants:
        top1 = (p.argmax(axis=2) == labels).mean()
        print(f"{name}: {brier_points(p, labels):.2f} points, top 1 {top1:.2%}")

    # Process a few trays at a time to keep memory use low.
    p = np.concatenate([probabilities(test[i:i + 32], beta, pairings)
                        for i in range(0, len(test), 32)])
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(axis=1), 1) and np.allclose(p.sum(axis=2), 1)
    df = pd.DataFrame(p.reshape(-1, 8), columns=[f"p{i}" for i in range(1, 9)])
    df.insert(0, "id", ids)
    df.to_csv(dest, index=False, float_format="%.11f")
    print(f"Wrote {len(df)} predictions to {dest}")


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(root, dest, epochs=80, device=None):
    root, dest = Path(root), Path(dest)
    start = time.monotonic()
    torch.manual_seed(1723)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    d = torch.device(device or default_device())
    print("Device", d, flush=True)
    x, y, _ = load(root, "train", d)
    # The first axis indexes trays. Splitting it keeps the eight rows together.
    split = np.random.default_rng(202612).permutation(len(y))
    nval = max(1, len(y) // 10)
    xv, yv = x[torch.as_tensor(split[:nval], device=d)], y[split[:nval]]
    xt = x[torch.as_tensor(split[nval:], device=d)]
    yt = torch.as_tensor(y[split[nval:]], device=d)
    del x
    net = PairNet().to(d, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    batch_size = 16
    steps = math.ceil(len(xt) / batch_size)
    train_start = time.monotonic()
    print(f"Split {len(xt)} train, {nval} validation trays. Load {train_start-start:.1f}s", flush=True)
    best = -1
    for epoch in range(epochs):
        net.train()
        losses = []
        order = torch.randperm(len(xt), device=d)
        for k, index in enumerate(order.split(batch_size)):
            # Warm up for one epoch, then gradually lower the learning rate.
            f = (epoch * steps + k) / (steps * epochs)
            warm = min(1.0, 0.2 + (epoch * steps + k) / steps)
            opt.param_groups[0]["lr"] = 0.0025 * warm * (0.05 + 0.95 * math.cos(f * math.pi / 2)**2)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(transform(xt[index])), yt[index])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        loss = torch.stack(losses).mean().item()
        # A quick validation pass picks the checkpoint without enumerating
        # all pairings at the end of every epoch.
        scores = predict(net, xv)
        points = brier_points(softmax(18 * scores, axis=2), yv)
        elapsed = time.monotonic() - train_start
        print(f"Epoch {epoch+1:2d} ({elapsed:.1f}s)  loss {loss:.4f}  row points {points:.2f}", flush=True)
        if points > best:
            best = points
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(state)
    angles = (0, -6, 6)
    single = predict(net, xv)
    valid = predict(net, xv, angles)
    x_test, _, ids = load(root, "test", d)
    test = predict(net, x_test, angles)
    evaluate_and_write(single, valid, yv, test, ids, dest)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=here / "dataset")
    parser.add_argument("output", nargs="?", type=Path, default=here / "submission.csv")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=80)
    # Colab's runpy inherits the notebook kernel's command line.
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    main(args.data, args.output, args.epochs, args.device)
