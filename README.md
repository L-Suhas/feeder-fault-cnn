[![DOI](https://zenodo.org/badge/github/1507126091.svg)](https://doi.org/10.5281/zenodo.25540656)
# Distinguishing Feeder Faults from Load Changes with Sparse Sensing

**A CNN approach on time-frequency images of sparse current measurements**

Pattern Recognition course project, Phase II · Arya Nevase & Suhas Lingampalli

[![DOI](https://zenodo.org/badge/DOI/ZENODO_DOI_HERE.svg)](https://doi.org/ZENODO_DOI_HERE)
[![Kaggle notebook](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/lingampallisuhas/notebook76b0dea752)
[![Kaggle dataset](https://img.shields.io/badge/Kaggle-dataset-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/lingampallisuhas/feeder-events-sparse-sensing-spectrograms)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

A distribution feeder carries power from a substation to customers. A **fault** (short circuit) must trip the
protection; a **load change** (customers switching equipment, motor starts) must not. Both cause sudden current
changes, and utilities can afford only a few sensors per feeder (**sparse sensing**).

This project classifies 200 ms current windows from **three sparse sensors** into six classes
(normal, load increase, load decrease, single-line-to-ground, line-to-line and three-phase fault). Each window is
converted into a **spectrogram image** and classified with a **custom CNN**, compared against **EfficientNetB0
transfer learning**. A React + FastAPI web app runs the trained model live.

## Key results (test set, 900 images)

| Model | Accuracy | Macro F1 | Macro AUC | Fault-vs-load accuracy | Load changes called faults | Faults called load changes |
|---|---|---|---|---|---|---|
| **Custom CNN** (1.2 M params) | **96.7 %** | **0.967** | **0.998** | **96.7 %** | 0.0 % | 0.2 % |
| EfficientNetB0, ImageNet transfer learning (4.1 M params) | 65.7 % | 0.660 | 0.915 | 76.7 % | 0.0 % | 3.1 % |

**Sparse-sensing ablation (custom CNN, retrained for each sensor set):**

| Sensors available | Accuracy | Macro F1 | Fault-vs-load accuracy |
|---|---|---|---|
| S1 only (substation) | 76.3 % | 0.743 | 91.6 % |
| S1 + S3 | 86.1 % | 0.859 | 93.6 % |
| S1 + S2 + S3 | 96.7 % | 0.967 | 96.7 % |

**Findings**

- **RQ1:** the custom CNN separates faults from load changes reliably: no load change was classified as a fault,
  and only 0.2 % of faults were missed as load changes. All three fault classes reach F1 ≥ 0.997.
- **RQ2:** every added sensor helps: accuracy rises from 76.3 % (substation only) to 96.7 % (three sensors).
- **RQ3:** transfer learning from ImageNet performed far worse (65.7 %). Its features come from natural photos,
  while these images are time-frequency maps whose colour channels are sensors.
- **RQ4:** the CNN is robust: 94.9–98.8 % accuracy in every 5 dB noise band (20–40 dB SNR), 95.6–97.4 % for every
  event location, and ≥ 98.2 % on faults up to 20 Ω fault resistance.
- **Main remaining error:** some load increases are classified as *normal* (load-increase recall 0.85), mostly
  small load steps far from the sensors.

<p align="center">
  <img src="results/figures/confusion_matrix_custom_cnn.png" width="85%" alt="Confusion matrix of the custom CNN">
</p>
<p align="center">
  <img src="results/figures/sensor_ablation.png" width="48%" alt="Sensor ablation">
  <img src="results/figures/model_comparison.png" width="48%" alt="Model comparison">
</p>
<p align="center">
  <img src="results/figures/gradcam_custom_cnn.png" width="95%" alt="Grad-CAM of the custom CNN">
</p>

## Dataset

**FeederEvent-SparseSense**: a simulated dataset created for this project (no public dataset combines waveforms,
several sensors on one feeder and labelled load changes).

- **Kaggle:** <https://www.kaggle.com/datasets/lingampallisuhas/feeder-events-sparse-sensing-spectrograms>
- **Regenerate locally:** `src/generate_dataset.py` + `src/make_images.py` (fixed seed 42, identical output)

| Property | Value |
|---|---|
| Images | 6,000 (1,000 per class, balanced) |
| Classes | 6: `normal`, `load_increase`, `load_decrease`, `fault_slg`, `fault_ll`, `fault_3ph` |
| Image type | 128 × 128 RGB PNG; STFT spectrogram 0–400 Hz on a fixed dB scale; R/G/B = sensors S1/S2/S3; three bands = phases a/b/c |
| Raw signal | 3 sensors × 3 phase currents, 200 ms at 3.2 kHz (640 samples) |
| Randomised | event time, location, fault resistance 0.1–20 Ω, load step 10–60 %, motor-start inrush, harmonics, noise 20–40 dB SNR |
| Split | stratified 70 / 15 / 15 → 4,200 / 900 / 900 |

<p align="center">
  <img src="results/figures/example_waveforms.png" width="95%" alt="Example waveform per class">
</p>

## Methodology

1. **Simulation** of a radial feeder with sensors at the substation (S1), mid-feeder (S2) and feeder end (S3);
   each sensor measures the current of everything downstream of it.
2. **Preprocessing:** STFT spectrograms (1-cycle window, 0–400 Hz), fixed dB scaling, 128 × 128 resize, one colour
   channel per sensor; pixel normalisation inside each model.
3. **Augmentation** (training set only, physically meaningful): time shift, sensor gain, Gaussian noise, time
   masking. No flips or rotations.
4. **Custom CNN:** 4 blocks of [Conv 3×3 → BN → ReLU] × 2 → MaxPool → Dropout (32/64/128/256 filters), global average
   pooling, Dense 128, softmax over 6 classes. Adam, early stopping, learning-rate reduction.
5. **Transfer learning:** EfficientNetB0 (ImageNet), frozen base then top-40-layer fine-tuning.
6. **Evaluation:** accuracy, macro F1, per-class report, confusion matrix, ROC/AUC, fault-vs-load metrics,
   Grad-CAM, error analysis by SNR / location / fault resistance, sensor ablation.

## Repository structure

```
feeder-fault-cnn/
├── src/
│   ├── generate_dataset.py     # simulates the 6,000 feeder events (signals + metadata)
│   ├── make_images.py          # converts signals to 128×128 spectrogram images
│   └── train_evaluate.py       # script version of the notebook
├── notebooks/
│   └── feeder_fault_cnn.ipynb  # MAIN: loading, split, augmentation, CNN, transfer learning, evaluation
├── models/
│   └── custom_cnn.keras        # trained custom CNN (used by the web app)
├── results/
│   ├── figures/                # all saved figures
│   └── tables/                 # all saved tables (CSV)
├── api/                        # FastAPI backend serving the model
├── frontend/                   # React (Vite) web app
├── docs/                       # proposal and screenshots
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## How to run

Requirements: Python 3.10–3.12, Node.js 18+ (only for the web app).

### 1. Set up Python

```bash
git clone https://github.com/L-Suhas/feeder-fault-cnn.git
cd feeder-fault-cnn
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate the dataset (≈ 15 s)

```bash
python src/generate_dataset.py --n-per-class 1000 --seed 42 --out data/raw --plot
python src/make_images.py --plot
```

Or download the images from the [Kaggle dataset](https://www.kaggle.com/datasets/lingampallisuhas/feeder-events-sparse-sensing-spectrograms).

### 3. Train and evaluate

- **Recommended:** open the [Kaggle notebook](https://www.kaggle.com/code/lingampallisuhas/notebook76b0dea752),
  attach the dataset, set Accelerator = GPU and Internet = On, then Run All (≈ 30 min).
- **Locally:** `jupyter notebook notebooks/feeder_fault_cnn.ipynb`, or `python src/train_evaluate.py`
  (slow without a GPU).

Figures are written to `results/figures/`, tables to `results/tables/`, models to `models/`.

### 4. Run the web app

Terminal 1, backend (from the project root):

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Terminal 2, frontend:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Choose an event type, press **Simulate and classify**, and the app shows the
three-sensor waveforms, the spectrogram, the CNN prediction with probabilities, a Grad-CAM heatmap and the event
details. You can also drop a spectrogram PNG from `data/images/` to classify it.

<p align="center">
  <img src="docs/screenshots/simulate.png" width="95%" alt="Web app classifying a simulated line-to-line fault with 99.7 % confidence">
</p>

## Limitations

- The data is simulated: fault-current magnitude follows a simplified rule rather than a full network impedance
  model, only currents are measured, and faults are not cleared within the window. Validation on field
  recordings or an OpenDSS/Simulink feeder model is future work.
- Results come from a single training run; differences of 1–2 points between setups are within run-to-run variation.
- The web app is a local demonstration tool, not protection equipment.

## Authors

- **Arya Nevase** ([@arya092004](https://github.com/arya092004))
- **Suhas Lingampalli** ([@L-Suhas](https://github.com/L-Suhas))

## Citation

If you use this work, please cite it via the Zenodo DOI ([CITATION.cff](CITATION.cff)):

> Nevase, A., & Lingampalli, S. (2026). *Distinguishing Feeder Faults from Load Changes with Sparse Sensing: A CNN
> Approach on Time-Frequency Images* (v1.0). Zenodo. https://doi.org/ZENODO_DOI_HERE

## License

Released under the [MIT License](LICENSE).
