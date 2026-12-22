"""
make_images.py
--------------
Converts the raw waveform dataset into an image dataset for the CNN.

Input : data/raw/feeder_events.npz   X: (n, 3 sensors, 3 phases, 640), y: (n,)
Output: data/images/<class_name>/sample_XXXXX.png   (128 x 128 RGB)

How one image is built
----------------------
1. For every sensor and every phase, compute a Short-Time Fourier Transform
   (STFT) spectrogram: 1-cycle window (64 samples), hop of 8 samples.
   Only 0-400 Hz is kept (DC offset, fundamental, 3rd/5th/7th harmonics),
   because that is where faults and load changes differ; higher bins are
   mostly noise. This gives 9 frequency bins (50 Hz apart) x 73 time frames.
2. Convert magnitude to decibels and clip to a FIXED range [-30, 70] dB.
   The range is fixed (not normalised per image) so that the image keeps the
   absolute size of the current: a fault (thousands of amps) must look
   brighter than a load change (hundreds of amps).
3. Stack the three phase spectrograms of one sensor on top of each other
   (phase a top, b middle, c bottom), low frequencies at the bottom of each band.
4. Resize to 128 x 128 and scale to 0-255.
5. Use one colour channel per sensor: R = S1 (substation), G = S2 (mid-feeder),
   B = S3 (feeder end). The 3-channel image fits ImageNet transfer-learning
   models directly, and a missing sensor can be simulated by zeroing a channel.

Usage
-----
    python src/make_images.py --raw data/raw --out data/images --plot
"""

import argparse
import json
import os

import cv2
import numpy as np
from scipy.signal import stft

FS = 3200
NPERSEG = 64          # one cycle at 50 Hz
NOVERLAP = 56         # hop = 8 samples (2.5 ms)
DB_MIN, DB_MAX = -30.0, 70.0
IMG_SIZE = 128
F_MAX = 400           # highest frequency kept (Hz)


def signals_to_images(X):
    """X: (n, 3, 3, 640) -> uint8 images (n, 128, 128, 3)."""
    f, _, Z = stft(X, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP, axis=-1,
                   boundary=None, padded=False)          # no edge padding artifacts
    Z = Z[..., f <= F_MAX, :]                            # keep 0-400 Hz
    db = 20 * np.log10(np.abs(Z) + 1e-3)                 # (n, 3, 3, 9, 73)
    db = np.clip(db, DB_MIN, DB_MAX)
    norm = (db - DB_MIN) / (DB_MAX - DB_MIN)            # 0..1
    norm = norm[..., ::-1, :]                            # low frequency at the bottom

    n = X.shape[0]
    images = np.zeros((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for i in range(n):
        for s in range(3):                               # sensor -> colour channel
            band = np.concatenate([norm[i, s, p] for p in range(3)], axis=0)  # (27, 73)
            band = cv2.resize(band.astype(np.float32), (IMG_SIZE, IMG_SIZE),
                              interpolation=cv2.INTER_LINEAR)
            images[i, :, :, s] = np.clip(band * 255, 0, 255).astype(np.uint8)
    return images


def plot_examples(images, y, classes, out_png):
    """One image per class, plus each sensor channel shown separately."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(classes), 4, figsize=(10, 2.4 * len(classes)))
    titles = ["RGB (all sensors)", "S1 substation", "S2 mid-feeder", "S3 feeder end"]
    for label, cls in enumerate(classes):
        img = images[np.where(y == label)[0][0]]
        axes[label, 0].imshow(img)
        for s in range(3):
            axes[label, s + 1].imshow(img[:, :, s], cmap="magma", vmin=0, vmax=255)
        axes[label, 0].set_ylabel(cls, fontsize=10)
        for c in range(4):
            axes[label, c].set_xticks([])
            axes[label, c].set_yticks([])
            if label == 0:
                axes[label, c].set_title(titles[c], fontsize=10)
    fig.suptitle("Spectrogram images (each band: phase a / b / c, time left to right)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/images")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--plot", action="store_true",
                    help="also save results/figures/example_images.png")
    args = ap.parse_args()

    data = np.load(os.path.join(args.raw, "feeder_events.npz"))
    X, y = data["X"], data["y"]
    with open(os.path.join(args.raw, "classes.json")) as f:
        classes = json.load(f)

    for cls in classes:
        os.makedirs(os.path.join(args.out, cls), exist_ok=True)

    first_images = None
    for start in range(0, len(y), args.batch):              # batches keep memory low
        imgs = signals_to_images(X[start:start + args.batch])
        for j, img in enumerate(imgs):
            idx = start + j
            path = os.path.join(args.out, classes[y[idx]], f"sample_{idx:05d}.png")
            cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))  # OpenCV saves BGR
        print(f"  {min(start + args.batch, len(y))}/{len(y)} images written")

    print(f"Saved {len(y)} images to {args.out}/<class>/")

    if args.plot:
        # one example per class, taken from the first sample of each class
        idx = np.array([np.where(y == k)[0][0] for k in range(len(classes))])
        imgs = signals_to_images(X[idx])
        os.makedirs("results/figures", exist_ok=True)
        plot_examples(imgs, np.arange(len(classes)), classes,
                      "results/figures/example_images.png")
        print("Saved results/figures/example_images.png")


if __name__ == "__main__":
    main()
