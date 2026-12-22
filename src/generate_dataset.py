"""
generate_dataset.py
-------------------
Synthetic dataset generator for the project
"Distinguishing Feeder Faults from Load Changes with Sparse Sensing".

What it simulates
-----------------
A radial distribution feeder with THREE sparse current sensors:

    Substation                                         Feeder end
    [S1]----- segment 0 -----[S2]----- segment 1 -----[S3]----- segment 2
       (load L0)                  (load L1)                (load L2)

* Sensor S1 sees the current of all loads (L0 + L1 + L2).
* Sensor S2 sees L1 + L2, and sensor S3 sees only L2.
* An event (fault or load change) happens in one segment. Only the sensors
  UPSTREAM of the event see its current directly, which is what makes the
  "sparse sensing" question interesting: fewer sensors means less information.

Classes (6)
-----------
0 normal          - steady load with small random drift
1 load_increase   - load step up by 10-60 %, sometimes with motor-start inrush
2 load_decrease   - load step down by 10-60 %
3 fault_slg       - single-line-to-ground fault (one phase)
4 fault_ll        - line-to-line fault (two phases)
5 fault_3ph       - balanced three-phase fault

Randomised per sample: load sizes, power factor, phase unbalance, harmonics,
event inception time / point-on-wave, event segment (location), fault
resistance, DC-offset time constant, load-step size, and noise level (SNR).

Output
------
<out>/feeder_events.npz   X: (n_samples, 3 sensors, 3 phases, 640) float32
                          y: (n_samples,) int labels
<out>/metadata.csv        one row of event parameters per sample
<out>/classes.json        class names in label order

Usage
-----
    python src/generate_dataset.py --n-per-class 1000 --seed 42 --out data/raw --plot
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Global signal settings
# ----------------------------------------------------------------------------
F_NOM = 50                      # nominal grid frequency (Hz)
FS = 3200                       # sampling rate (Hz) -> 64 samples per cycle
N_CYCLES = 10                   # window length in cycles (200 ms)
N = FS // F_NOM * N_CYCLES      # samples per window = 640
T = np.arange(N) / FS           # time axis (s)
W = 2 * np.pi * F_NOM           # angular frequency (rad/s)

N_SENSORS = 3
N_PHASES = 3
PHASE_SHIFT = np.deg2rad([0.0, -120.0, 120.0])   # phases a, b, c

CLASSES = ["normal", "load_increase", "load_decrease",
           "fault_slg", "fault_ll", "fault_3ph"]


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def load_currents(rng, amp, pf_angle, theta0):
    """Three-phase load current (3, N) with slight unbalance and harmonics."""
    i = np.zeros((N_PHASES, N))
    h3, h5 = rng.uniform(0.01, 0.03), rng.uniform(0.01, 0.04)   # harmonic ratios
    for p in range(N_PHASES):
        a = amp * rng.uniform(0.95, 1.05)                        # unbalance
        ang = theta0 + PHASE_SHIFT[p] - pf_angle
        i[p] = (a * np.sin(W * T + ang)
                + a * h3 * np.sin(3 * (W * T + ang))
                + a * h5 * np.sin(5 * (W * T + ang)))
    return i


def step_envelope(t0, delta, tau):
    """Envelope 1 before t0, smoothly moving to (1 + delta) after t0."""
    env = np.ones(N)
    after = T >= t0
    env[after] = 1 + delta * (1 - np.exp(-(T[after] - t0) / tau))
    return env


def fault_current(peak, alpha, phi, tau, t0):
    """Fault current with decaying DC offset, zero before inception t0.

    peak  : peak AC fault current (A)
    alpha : source voltage angle at the inception instant (rad)
    phi   : fault impedance angle (rad), current lags voltage by phi
    tau   : DC-offset time constant (s)
    """
    i = np.zeros(N)
    after = T >= t0
    dt = T[after] - t0
    i[after] = peak * (np.sin(W * dt + alpha - phi)
                       - np.sin(alpha - phi) * np.exp(-dt / tau))
    return i


def add_noise(rng, x, snr_db):
    """Add white Gaussian noise to each channel at the given SNR (dB)."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True))
    std = rms / (10 ** (snr_db / 20))
    return x + rng.normal(0.0, 1.0, x.shape) * std


# ----------------------------------------------------------------------------
# One sample
# ----------------------------------------------------------------------------
def simulate_event(rng, label):
    """Simulate one window. Returns (signal (3, 3, N), metadata dict)."""
    cls = CLASSES[label]

    # --- operating point -----------------------------------------------------
    load_amp = rng.uniform(50, 150, size=3)          # peak current of L0, L1, L2 (A)
    pf_ang = np.deg2rad(rng.uniform(15, 35, size=3)) # load power-factor angles
    theta0 = rng.uniform(0, 2 * np.pi)               # random point-on-wave
    t0 = rng.uniform(3, 6) / F_NOM                   # event inception (3rd-6th cycle)
    seg = int(rng.integers(0, 3))                    # event location: segment 0, 1 or 2
    snr = rng.uniform(20, 40)                        # measurement noise level (dB)

    meta = dict(label=label, cls=cls, segment=seg, t0_ms=round(t0 * 1000, 2),
                snr_db=round(snr, 2), fault_r_ohm=np.nan, step_pct=np.nan,
                inrush=False, phases="")

    # per-load, per-phase envelopes (amplitude multipliers over time)
    env = np.ones((3, N_PHASES, N))
    fault = np.zeros((N_PHASES, N))                  # fault current at the fault point

    if cls == "normal":
        for m in range(3):                           # slow random drift of +-3 %
            drift = rng.uniform(-0.03, 0.03)
            env[m] *= 1 + drift * T / T[-1]
        meta["segment"] = -1

    elif cls in ("load_increase", "load_decrease"):
        step = rng.uniform(0.10, 0.60) * (1 if cls == "load_increase" else -1)
        tau = rng.uniform(0.005, 0.02)
        env[seg] *= step_envelope(t0, step, tau)
        meta["step_pct"] = round(step * 100, 1)
        # some load increases are motor starts: large decaying inrush
        if cls == "load_increase" and rng.random() < 0.4:
            k = rng.uniform(1.5, 4.0)
            tau_m = rng.uniform(0.03, 0.08)
            after = T >= t0
            inrush = np.ones(N)
            inrush[after] += (k - 1) * np.exp(-(T[after] - t0) / tau_m)
            env[seg] *= inrush
            meta["inrush"] = True

    else:  # faults
        rf = float(np.exp(rng.uniform(np.log(0.1), np.log(20))))   # fault resistance (ohm)
        upstream_load = load_amp[seg:].sum()
        # fault current is larger for low Rf and close-in faults
        mult = 20.0 / (1 + 0.6 * seg) / (1 + rf / 5.0)
        peak = upstream_load * max(mult, 1.2)
        phi = np.deg2rad(rng.uniform(60, 85))
        tau = rng.uniform(0.01, 0.04)
        sag = np.clip(rf / (rf + 2.0), 0.05, 0.9)   # voltage sag seen by downstream loads
        meta["fault_r_ohm"] = round(rf, 3)

        if cls == "fault_slg":
            ph = [int(rng.integers(0, 3))]
            p = ph[0]
            fault[p] = fault_current(peak, theta0 + PHASE_SHIFT[p] + W * t0, phi, tau, t0)
        elif cls == "fault_ll":
            ph = sorted(rng.choice(3, size=2, replace=False).tolist())
            p, q = ph
            alpha = theta0 + PHASE_SHIFT[p] + W * t0 + np.deg2rad(30)  # line-line voltage
            i_f = fault_current(peak * 0.87, alpha, phi, tau, t0)
            fault[p], fault[q] = i_f, -i_f           # flows out on p, returns on q
        else:  # fault_3ph
            ph = [0, 1, 2]
            for p in ph:
                fault[p] = fault_current(peak, theta0 + PHASE_SHIFT[p] + W * t0, phi, tau, t0)

        # loads downstream of the fault see a voltage sag on the faulted phases
        sag_env = step_envelope(t0, sag - 1.0, 0.002)
        for m in range(seg + 1, 3):
            for p in ph:
                env[m, p] *= sag_env
        meta["phases"] = "".join("abc"[p] for p in ph)

    # --- assemble the three load currents ------------------------------------
    loads = np.stack([load_currents(rng, load_amp[m], pf_ang[m], theta0) * env[m]
                      for m in range(3)])        # (3 loads, 3 phases, N)

    # --- what each sensor measures -------------------------------------------
    x = np.zeros((N_SENSORS, N_PHASES, N))
    for k in range(N_SENSORS):
        x[k] = loads[k:].sum(axis=0)             # all loads downstream of sensor k
        if cls.startswith("fault") and seg >= k:
            x[k] += fault                        # sensor is upstream of the fault

    x = add_noise(rng, x, snr)
    return x.astype(np.float32), meta


# ----------------------------------------------------------------------------
# Whole dataset
# ----------------------------------------------------------------------------
def generate(n_per_class, seed):
    rng = np.random.default_rng(seed)
    X, y, metas = [], [], []
    for label in range(len(CLASSES)):
        for _ in range(n_per_class):
            x, meta = simulate_event(rng, label)
            X.append(x)
            y.append(label)
            metas.append(meta)
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    meta_df = pd.DataFrame(metas)
    meta_df.insert(0, "sample_id", np.arange(len(y)))
    return X, y, meta_df


def plot_examples(X, y, out_png):
    """Save one example per class (sensor S1, all three phases)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    for label, ax in enumerate(axes.ravel()):
        idx = np.where(y == label)[0][0]
        for p, c in zip(range(3), ["tab:red", "tab:green", "tab:blue"]):
            ax.plot(T * 1000, X[idx, 0, p], color=c, lw=0.8, label=f"phase {'abc'[p]}")
        ax.set_title(CLASSES[label])
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("current at S1 (A)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Example waveform of each class (substation sensor S1)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--plot", action="store_true",
                    help="also save results/figures/example_waveforms.png")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    X, y, meta = generate(args.n_per_class, args.seed)

    np.savez_compressed(os.path.join(args.out, "feeder_events.npz"), X=X, y=y)
    meta.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    with open(os.path.join(args.out, "classes.json"), "w") as f:
        json.dump(CLASSES, f, indent=2)

    print(f"Saved {len(y)} samples, X shape {X.shape} to {args.out}")
    print(meta["cls"].value_counts().sort_index().to_string())

    if args.plot:
        os.makedirs("results/figures", exist_ok=True)
        plot_examples(X, y, "results/figures/example_waveforms.png")
        print("Saved results/figures/example_waveforms.png")


if __name__ == "__main__":
    main()
