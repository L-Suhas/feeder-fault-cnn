"""
train_evaluate.py
-----------------
Script version of notebooks/feeder_fault_cnn.ipynb (same code, same results).
Run from the project root after generate_dataset.py and make_images.py:

    python src/train_evaluate.py

Figures go to results/figures/, tables to results/tables/, models to models/.
Tip: set RUN_ABLATION = False below for a faster first run on a laptop CPU.
"""


import matplotlib
matplotlib.use("Agg")          # save figures to files, no pop-up windows


def display(*objs):
    # stand-in for the notebook display() function
    for o in objs:
        print(o.data if hasattr(o, "data") else o)



# ============================================================================
# # Distinguishing Feeder Faults from Load Changes with Sparse Sensing
# ### A CNN approach on time-frequency images of sparse current measurements
#
# **Course:** Pattern Recognition, Project Phase II
#
# This notebook contains the full, reproducible pipeline:
#
# 1. Setup and configuration
# 2. Dataset loading (spectrogram images + metadata)
# 3. Preprocessing and stratified train / validation / test split (70 / 15 / 15)
# 4. Data augmentation (physically meaningful for spectrograms)
# 5. Custom CNN: design and training
# 6. Transfer learning: EfficientNetB0 (ImageNet), frozen then fine-tuned
# 7. Evaluation: accuracy/loss curves, confusion matrix, classification report, ROC curves
# 8. Model comparison table
# 9. Grad-CAM explanations
# 10. Error analysis (by noise level, fault resistance and event location)
# 11. Sparse-sensing ablation: how much is lost with fewer sensors
# 12. Summary of answers to the research questions
#
# **Dataset.** Images are produced by `src/generate_dataset.py` and `src/make_images.py`
# in the GitHub repository (fixed seed 42, so anyone can regenerate the exact same data).
# Each 128x128 RGB image is a stack of 0-400 Hz STFT spectrograms of the three phase currents;
# the colour channels are the three sparse sensors (R = substation S1, G = mid-feeder S2, B = feeder end S3).
#
# **Kaggle settings:** Accelerator = GPU (T4 or P100), Internet = On (needed to download the ImageNet weights).
# ============================================================================


# ============================================================================
# ## 1. Setup and configuration
# ============================================================================

import os, time, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, roc_curve, roc_auc_score)
from sklearn.preprocessing import label_binarize

import tensorflow as tf
import keras
from keras import layers

print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

# ---------------- configuration ----------------
SEED = 42
IMG_SIZE = 128
BATCH = 64
EPOCHS_CNN = 40            # early stopping usually stops earlier
EPOCHS_TL_HEAD = 10        # transfer learning, phase 1 (frozen base)
EPOCHS_TL_FINE = 15        # transfer learning, phase 2 (fine-tuning)
RUN_ABLATION = True        # sparse-sensing experiment (retrains the CNN 3 times)
EPOCHS_ABLATION = 25

CLASSES = ["normal", "load_increase", "load_decrease",
           "fault_slg", "fault_ll", "fault_3ph"]
N_CLASSES = len(CLASSES)
# coarse groups used for the main research question (fault vs load change)
GROUP_OF_CLASS = np.array([0, 1, 1, 2, 2, 2])          # 0 normal, 1 load change, 2 fault
GROUP_NAMES = ["normal", "load change", "fault"]

FIG_DIR = Path("results/figures"); FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = Path("results/tables");  TAB_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models");        MODEL_DIR.mkdir(parents=True, exist_ok=True)

keras.utils.set_random_seed(SEED)   # seeds Python, NumPy and TensorFlow
AUTOTUNE = tf.data.AUTOTUNE

def savefig(name):
    # Save the current matplotlib figure to results/figures/<name>.png
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("saved", path)


# ============================================================================
# ## 2. Dataset loading
# The notebook looks for a folder that contains the six class folders, first in `data/images`
# (running locally from the repository) and then anywhere under `/kaggle/input` (Kaggle dataset).
# `metadata.csv` (event parameters such as SNR, fault resistance and location) is optional;
# if found, it is used for the error analysis in section 10.
# ============================================================================

def find_image_root():
    # Return the first folder that contains all six class sub-folders.
    for base in [Path("data/images"), Path("/kaggle/input")]:
        if not base.exists():
            continue
        for dirpath, dirnames, _ in os.walk(base):
            if all(c in dirnames for c in CLASSES):
                return Path(dirpath)
    raise FileNotFoundError(
        "Image folders not found. Run `python src/generate_dataset.py` and "
        "`python src/make_images.py`, or attach the Kaggle dataset to this notebook.")

def find_metadata(image_root):
    # metadata.csv may sit next to the images, in data/raw, or anywhere in /kaggle/input.
    for p in [image_root / "metadata.csv", image_root.parent / "metadata.csv",
              image_root.parent / "raw" / "metadata.csv", Path("data/raw/metadata.csv")]:
        if p.exists():
            return p
    if Path("/kaggle/input").exists():
        hits = list(Path("/kaggle/input").rglob("metadata.csv"))
        if hits:
            return hits[0]
    return None

IMAGE_ROOT = find_image_root()
print("Images found in:", IMAGE_ROOT)

paths, labels, sample_ids = [], [], []
for label, cls in enumerate(CLASSES):
    for p in sorted((IMAGE_ROOT / cls).glob("*.png")):
        paths.append(p)
        labels.append(label)
        sample_ids.append(int(re.findall(r"\d+", p.stem)[-1]))   # sample_00042.png -> 42

# load every image into memory as uint8 (6000 x 128 x 128 x 3 is about 300 MB)
X = np.stack([np.array(Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
              for p in paths]).astype(np.uint8)
y = np.array(labels, dtype=np.int64)
sample_ids = np.array(sample_ids)
print("X:", X.shape, X.dtype, "| y:", y.shape)

meta_path = find_metadata(IMAGE_ROOT)
META = pd.read_csv(meta_path).set_index("sample_id") if meta_path else None
print("Metadata:", meta_path if meta_path else "not found (section 10 will be skipped)")


# ============================================================================
# ### 2.1 Dataset description: class distribution and example images
# ============================================================================

counts = pd.Series(y).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES)
display(counts.to_frame("images"))
counts.to_frame("images").to_csv(TAB_DIR / "class_distribution.csv")

plt.figure(figsize=(8, 4))
sns.barplot(x=counts.index, y=counts.values, color="tab:blue")
plt.xticks(rotation=30, ha="right"); plt.ylabel("number of images")
plt.title("Class distribution")
savefig("class_distribution"); plt.close("all")

fig, axes = plt.subplots(1, N_CLASSES, figsize=(18, 3.4))
for k, ax in enumerate(axes):
    ax.imshow(X[np.where(y == k)[0][0]]); ax.set_title(CLASSES[k]); ax.axis("off")
plt.suptitle("One example image per class (R = S1, G = S2, B = S3)")
savefig("example_images_per_class"); plt.close("all")


# ============================================================================
# ## 3. Preprocessing and train / validation / test split
# * **Resizing:** images are already 128x128 (done in `make_images.py`); `resize` above guarantees it.
# * **Normalisation:** pixel values are kept at 0-255 here. Each model normalises inside itself:
#   the custom CNN uses a `Rescaling(1/255)` layer, and EfficientNetB0 includes its own ImageNet
#   preprocessing. Keeping normalisation inside the model means the saved model can be used
#   directly by the front end.
# * **Split:** stratified 70 / 15 / 15, so every class has the same share in each subset.
#   The split indices are saved for reproducibility.
# ============================================================================

idx = np.arange(len(y))
idx_train, idx_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=SEED)

X_train, y_train = X[idx_train], y[idx_train]
X_val,   y_val   = X[idx_val],   y[idx_val]
X_test,  y_test  = X[idx_test],  y[idx_test]
print(f"train {len(y_train)} | val {len(y_val)} | test {len(y_test)}")

split_df = pd.DataFrame({"sample_id": sample_ids, "class": [CLASSES[k] for k in y],
                         "split": "train"})
split_df.loc[idx_val, "split"] = "val"
split_df.loc[idx_test, "split"] = "test"
split_df.to_csv(TAB_DIR / "data_split.csv", index=False)
display(pd.crosstab(split_df["class"], split_df["split"]).reindex(CLASSES))


# ============================================================================
# ## 4. Data augmentation
# Ordinary image augmentations such as flips and rotations are **not physically meaningful**
# for spectrograms (a flipped spectrogram would mean time running backwards or frequencies swapped),
# so only augmentations that correspond to real measurement variation are used, on the training set only:
#
# | Augmentation | Physical meaning |
# |---|---|
# | Small horizontal shift (±5 %) | event starts slightly earlier or later in the window |
# | Small brightness change (±5 %) | sensor gain / calibration differences |
# | Gaussian noise | extra measurement noise |
# | Time masking (SpecAugment) | a few missing or corrupted time frames |
# ============================================================================

augment = keras.Sequential([
    layers.RandomTranslation(height_factor=0.0, width_factor=0.05, fill_mode="nearest"),
    layers.RandomBrightness(factor=0.05, value_range=(0, 255)),
], name="augmentation")

def add_noise(x, stddev=4.0):
    # Gaussian measurement noise on the 0-255 pixel scale
    return x + tf.random.normal(tf.shape(x), stddev=stddev)

def time_mask(x, max_width=10):
    # SpecAugment-style time masking: hide a random vertical stripe (up to 10 px) per image.
    b = tf.shape(x)[0]
    w = tf.random.uniform([b, 1], 0, max_width, dtype=tf.int32)
    x0 = tf.random.uniform([b, 1], 0, IMG_SIZE - max_width, dtype=tf.int32)
    cols = tf.range(IMG_SIZE)[None, :]
    m = tf.cast((cols >= x0) & (cols < x0 + w), x.dtype)[:, None, :, None]
    fill = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    return x * (1.0 - m) + fill * m

def make_ds(X_, y_, training=False, sensor_mask=None):
    # tf.data pipeline. sensor_mask (e.g. [1, 0, 1]) zeroes the channels of unused sensors.
    ds = tf.data.Dataset.from_tensor_slices((X_, y_))
    if training:
        ds = ds.shuffle(len(X_), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(lambda a, b: (tf.clip_by_value(time_mask(add_noise(augment(a, training=True))), 0, 255), b),
                    num_parallel_calls=AUTOTUNE)
    if sensor_mask is not None:
        m = tf.constant(sensor_mask, tf.float32)[None, None, None, :]
        ds = ds.map(lambda a, b: (a * m, b), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

ds_train = make_ds(X_train, y_train, training=True)
ds_val   = make_ds(X_val, y_val)
ds_test  = make_ds(X_test, y_test)

# visual check of the augmentation
batch_imgs, batch_lbls = next(iter(ds_train))
fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
for ax, img, lbl in zip(axes, batch_imgs[:6], batch_lbls[:6]):
    ax.imshow(img.numpy().astype("uint8")); ax.set_title(CLASSES[int(lbl)]); ax.axis("off")
plt.suptitle("Augmented training images")
savefig("augmented_examples"); plt.close("all")


# ============================================================================
# ## 5. Custom CNN
# Four convolutional blocks (32, 64, 128, 256 filters). Each block is
# Conv 3x3 → BatchNorm → ReLU → Conv 3x3 → BatchNorm → ReLU → MaxPool → Dropout,
# followed by global average pooling, a dense layer of 128 units and a softmax output.
# The last ReLU is named `last_conv` so Grad-CAM can use it.
# Training uses Adam, sparse categorical cross-entropy, early stopping on validation loss
# (patience 8, best weights restored) and learning-rate reduction on plateau.
# ============================================================================

def build_custom_cnn(n_classes=N_CLASSES, input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inp = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 255)(inp)                    # normalisation to 0-1
    filters = [32, 64, 128, 256]
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu", name="last_conv" if i == len(filters) - 1 else None)(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.1 * (i + 1))(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="custom_cnn")

def train(model, ds_tr, ds_va, epochs, lr, patience=8):
    # Compile and fit with early stopping; returns (history dict, training time in s).
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=3, min_lr=1e-6),
    ]
    t0 = time.time()
    hist = model.fit(ds_tr, validation_data=ds_va, epochs=epochs,
                     callbacks=callbacks, verbose=2)
    return hist.history, time.time() - t0

cnn = build_custom_cnn()
cnn.summary()

hist_cnn, time_cnn = train(cnn, ds_train, ds_val, EPOCHS_CNN, lr=1e-3)
cnn.save(MODEL_DIR / "custom_cnn.keras")
print(f"Custom CNN trained in {time_cnn:.0f} s")


# ============================================================================
# ## 6. Transfer learning: EfficientNetB0 (ImageNet)
# Two phases:
# 1. **Feature extraction:** the ImageNet base is frozen and only a new classification head is trained (lr = 1e-3).
# 2. **Fine-tuning:** the top 40 layers of the base are unfrozen (BatchNorm layers stay frozen) and trained with a small learning rate (lr = 1e-5).
#
# EfficientNetB0 expects pixel values in 0-255 and applies its own preprocessing internally.
# ============================================================================

def build_transfer_model(n_classes=N_CLASSES, input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_shape=input_shape)
    base.trainable = False
    inp = keras.Input(shape=input_shape)
    x = base(inp, training=False)          # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="efficientnet_b0_tl"), base

tl, tl_base = build_transfer_model()

# phase 1: frozen base
hist_tl1, t1 = train(tl, ds_train, ds_val, EPOCHS_TL_HEAD, lr=1e-3, patience=4)

# phase 2: fine-tune the top 40 layers
tl_base.trainable = True
for layer in tl_base.layers[:-40]:
    layer.trainable = False
for layer in tl_base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
hist_tl2, t2 = train(tl, ds_train, ds_val, EPOCHS_TL_FINE, lr=1e-5, patience=5)

hist_tl = {k: hist_tl1[k] + hist_tl2[k] for k in ["loss", "val_loss", "accuracy", "val_accuracy"]}
time_tl = t1 + t2
tl.save(MODEL_DIR / "efficientnet_b0_tl.keras")
print(f"EfficientNetB0 trained in {time_tl:.0f} s "
      f"(fine-tuning starts at epoch {len(hist_tl1['loss']) + 1})")


# ============================================================================
# ## 7. Evaluation
# ============================================================================

def plot_curves(hist, name, title, phase_break=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(hist[metric], label="train")
        ax.plot(hist["val_" + metric], label="validation")
        if phase_break:
            ax.axvline(phase_break - 0.5, color="grey", ls="--", label="start fine-tuning")
        ax.set_xlabel("epoch"); ax.set_ylabel(metric); ax.set_title(f"{title}: {metric}")
        ax.legend(); ax.grid(alpha=0.3)
    savefig(f"curves_{name}"); plt.close("all")

def plot_confusion(y_true, y_pred, name, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(N_CLASSES))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=CLASSES, yticklabels=CLASSES)
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", ax=axes[1], vmin=0, vmax=1,
                xticklabels=CLASSES, yticklabels=CLASSES)
    for ax, t in zip(axes, ["counts", "normalised by true class"]):
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title} ({t})")
        ax.tick_params(axis="x", rotation=35)
    savefig(f"confusion_matrix_{name}"); plt.close("all")

def plot_roc(y_true, prob, name, title):
    yb = label_binarize(y_true, classes=range(N_CLASSES))
    plt.figure(figsize=(6.5, 5.5))
    for k in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(yb[:, k], prob[:, k])
        plt.plot(fpr, tpr, label=f"{CLASSES[k]} (AUC {roc_auc_score(yb[:, k], prob[:, k]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
    plt.title(f"ROC curves (one-vs-rest): {title}"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    savefig(f"roc_{name}"); plt.close("all")

def evaluate(model, X_, y_, name, title, sensor_mask=None, plots=True):
    # Full evaluation on the test set; returns a dict of metrics, probabilities and predictions.
    t0 = time.time()
    prob = model.predict(make_ds(X_, y_, sensor_mask=sensor_mask), verbose=0)
    ms_per_sample = (time.time() - t0) / len(y_) * 1000
    pred = prob.argmax(axis=1)

    # main research question: fault vs load change (ignoring the 'normal' class)
    g_true, g_pred = GROUP_OF_CLASS[y_], GROUP_OF_CLASS[pred]
    sel = g_true > 0
    fault_vs_load_acc = (g_true[sel] == g_pred[sel]).mean()
    load_as_fault = ((g_true == 1) & (g_pred == 2)).sum() / max((g_true == 1).sum(), 1)
    fault_as_load = ((g_true == 2) & (g_pred == 1)).sum() / max((g_true == 2).sum(), 1)

    res = dict(model=title,
               params=model.count_params(),
               test_accuracy=accuracy_score(y_, pred),
               macro_f1=f1_score(y_, pred, average="macro"),
               macro_auc=roc_auc_score(y_, prob, multi_class="ovr", average="macro"),
               fault_vs_load_accuracy=fault_vs_load_acc,
               load_changes_called_fault=load_as_fault,
               faults_called_load_change=fault_as_load,
               inference_ms_per_sample=ms_per_sample)
    if plots:
        report = classification_report(y_, pred, target_names=CLASSES, digits=4)
        print(report)
        pd.DataFrame(classification_report(y_, pred, target_names=CLASSES, output_dict=True)
                     ).T.to_csv(TAB_DIR / f"classification_report_{name}.csv")
        plot_confusion(y_, pred, name, title)
        plot_roc(y_, prob, name, title)
    return res, prob, pred


# ============================================================================
# ### 7.1 Custom CNN
# ============================================================================

plot_curves(hist_cnn, "custom_cnn", "Custom CNN")
res_cnn, prob_cnn, pred_cnn = evaluate(cnn, X_test, y_test, "custom_cnn", "Custom CNN")
res_cnn["train_time_s"] = time_cnn
print(pd.Series(res_cnn))


# ============================================================================
# ### 7.2 EfficientNetB0 (transfer learning)
# ============================================================================

plot_curves(hist_tl, "efficientnet_b0", "EfficientNetB0", phase_break=len(hist_tl1["loss"]))
res_tl, prob_tl, pred_tl = evaluate(tl, X_test, y_test, "efficientnet_b0", "EfficientNetB0 (TL)")
res_tl["train_time_s"] = time_tl
print(pd.Series(res_tl))


# ============================================================================
# ## 8. Model comparison
# ============================================================================

comparison = pd.DataFrame([res_cnn, res_tl]).set_index("model")
comparison.to_csv(TAB_DIR / "model_comparison.csv")
display(comparison.style.format({
    "params": "{:,.0f}", "test_accuracy": "{:.4f}", "macro_f1": "{:.4f}", "macro_auc": "{:.4f}",
    "fault_vs_load_accuracy": "{:.4f}", "load_changes_called_fault": "{:.4f}",
    "faults_called_load_change": "{:.4f}", "inference_ms_per_sample": "{:.2f}",
    "train_time_s": "{:.0f}"}))

ax = comparison[["test_accuracy", "macro_f1", "fault_vs_load_accuracy"]].plot.bar(
    figsize=(8, 4), rot=0)
ax.set_ylim(min(0.5, comparison[["test_accuracy", "macro_f1"]].values.min() - 0.05), 1.0)
ax.set_ylabel("score"); ax.set_title("Model comparison on the test set"); ax.grid(axis="y", alpha=0.3)
savefig("model_comparison"); plt.close("all")


# ============================================================================
# ## 9. Grad-CAM
# Grad-CAM highlights which regions of the spectrogram the custom CNN used for its decision.
# Each image is three horizontal bands (phase a, b, c, top to bottom) with time from left to right,
# so a good model should focus on the event onset in the affected phases.
# ============================================================================

def grad_cam(model, img, class_idx=None, layer_name="last_conv"):
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))           # importance of each feature map
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0].numpy()
    return cam, class_idx

fig, axes = plt.subplots(2, N_CLASSES, figsize=(18, 6.5))
for k in range(N_CLASSES):
    correct = np.where((y_test == k) & (pred_cnn == k))[0]
    i = correct[0] if len(correct) else np.where(y_test == k)[0][0]
    cam, _ = grad_cam(cnn, X_test[i], k)
    axes[0, k].imshow(X_test[i]); axes[0, k].set_title(CLASSES[k])
    axes[1, k].imshow(X_test[i]); axes[1, k].imshow(cam, cmap="jet", alpha=0.45)
    axes[0, k].axis("off"); axes[1, k].axis("off")
axes[0, 0].set_ylabel("input"); axes[1, 0].set_ylabel("Grad-CAM")
plt.suptitle("Grad-CAM of the custom CNN (one correctly classified test image per class)")
savefig("gradcam_custom_cnn"); plt.close("all")


# ============================================================================
# ## 10. Error analysis
# Misclassified test images, the most frequent confusions, and (if `metadata.csv` is available)
# accuracy as a function of noise level (SNR), fault resistance and event location.
# ============================================================================

wrong = np.where(pred_cnn != y_test)[0]
print(f"Custom CNN: {len(wrong)} of {len(y_test)} test images misclassified")

pairs = pd.Series([f"{CLASSES[t]} -> {CLASSES[p]}" for t, p in zip(y_test[wrong], pred_cnn[wrong])])
display(pairs.value_counts().head(10).to_frame("count"))

if len(wrong):
    n_show = min(12, len(wrong))
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong[:n_show]):
        ax.imshow(X_test[i])
        ax.set_title(f"true: {CLASSES[y_test[i]]}\npred: {CLASSES[pred_cnn[i]]}", fontsize=9)
    plt.suptitle("Misclassified test images (custom CNN)")
    savefig("misclassified_examples"); plt.close("all")

if META is not None:
    test_meta = META.loc[sample_ids[idx_test]].copy()
    test_meta["correct_cnn"] = (pred_cnn == y_test)
    test_meta["correct_tl"] = (pred_tl == y_test)

    test_meta["snr_bin"] = pd.cut(test_meta["snr_db"], [20, 25, 30, 35, 40], include_lowest=True)
    by_snr = test_meta.groupby("snr_bin", observed=True)[["correct_cnn", "correct_tl"]].mean()
    by_snr.columns = ["Custom CNN", "EfficientNetB0"]
    by_snr.to_csv(TAB_DIR / "accuracy_by_snr.csv")

    faults = test_meta[test_meta["cls"].str.startswith("fault")].copy()
    faults["rf_bin"] = pd.cut(faults["fault_r_ohm"], [0, 1, 5, 10, 20], include_lowest=True)
    by_rf = faults.groupby("rf_bin", observed=True)[["correct_cnn", "correct_tl"]].mean()
    by_rf.columns = ["Custom CNN", "EfficientNetB0"]
    by_rf.to_csv(TAB_DIR / "fault_accuracy_by_resistance.csv")

    events = test_meta[test_meta["segment"] >= 0]
    by_seg = events.groupby("segment")[["correct_cnn", "correct_tl"]].mean()
    by_seg.index = ["segment 0 (near substation)", "segment 1 (middle)", "segment 2 (feeder end)"][:len(by_seg)]
    by_seg.columns = ["Custom CNN", "EfficientNetB0"]
    by_seg.to_csv(TAB_DIR / "accuracy_by_location.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ax, df, t, xl in zip(axes, [by_snr, by_rf, by_seg],
                             ["Accuracy vs noise level", "Fault accuracy vs fault resistance",
                              "Accuracy vs event location"],
                             ["SNR (dB)", "fault resistance (ohm)", ""]):
        df.plot.bar(ax=ax, rot=15); ax.set_title(t); ax.set_xlabel(xl)
        ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02); ax.grid(axis="y", alpha=0.3)
    savefig("error_analysis"); plt.close("all")
    display(by_snr, by_rf, by_seg)
else:
    print("metadata.csv not found: skipping SNR / resistance / location analysis.")


# ============================================================================
# ## 11. Sparse-sensing ablation
# To measure the value of each sensor, the custom CNN is **retrained and tested** with only some
# sensors available (the channels of the missing sensors are set to zero in all splits):
#
# * S1 only (substation measurement, the minimum a utility normally has)
# * S1 + S3 (substation and feeder end)
# * S1 + S2 + S3 (all three sensors; the full model from section 5)
# ============================================================================

SENSOR_SETS = {"S1 only": [1, 0, 0], "S1 + S3": [1, 0, 1], "S1 + S2 + S3": [1, 1, 1]}
ablation = []
if RUN_ABLATION:
    for name, mask in SENSOR_SETS.items():
        if mask == [1, 1, 1]:
            r = dict(res_cnn)                        # reuse the full model trained above
        else:
            keras.utils.set_random_seed(SEED)
            m = build_custom_cnn()
            train(m, make_ds(X_train, y_train, training=True, sensor_mask=mask),
                  make_ds(X_val, y_val, sensor_mask=mask), EPOCHS_ABLATION, lr=1e-3)
            r, _, _ = evaluate(m, X_test, y_test, f"ablation_{name}", name,
                               sensor_mask=mask, plots=False)
        r["sensors"] = name
        ablation.append(r)
        print(f"{name:14s} accuracy {r['test_accuracy']:.4f} | "
              f"fault-vs-load {r['fault_vs_load_accuracy']:.4f}")

    abl = pd.DataFrame(ablation).set_index("sensors")[
        ["test_accuracy", "macro_f1", "fault_vs_load_accuracy",
         "load_changes_called_fault", "faults_called_load_change"]]
    abl.to_csv(TAB_DIR / "sensor_ablation.csv")
    display(abl)

    ax = abl[["test_accuracy", "macro_f1", "fault_vs_load_accuracy"]].plot(
        marker="o", figsize=(7, 4))
    ax.set_ylabel("score"); ax.set_xlabel("sensors available")
    ax.set_title("Effect of the number of sensors (custom CNN)"); ax.grid(alpha=0.3)
    savefig("sensor_ablation"); plt.close("all")


# ============================================================================
# ## 12. Summary of results
# ============================================================================

best = comparison["test_accuracy"].idxmax()
print("RQ1  Fault vs load change (custom CNN, 3 sensors): "
      f"{res_cnn['fault_vs_load_accuracy']:.2%} correct; "
      f"{res_cnn['load_changes_called_fault']:.2%} of load changes wrongly called faults.")
if RUN_ABLATION:
    s1 = abl.loc["S1 only", "test_accuracy"]; s3 = abl.loc["S1 + S2 + S3", "test_accuracy"]
    print(f"RQ2  Sparse sensing: accuracy {s1:.2%} with S1 only vs {s3:.2%} with all three sensors.")
print(f"RQ3  Custom CNN {res_cnn['test_accuracy']:.2%} vs EfficientNetB0 "
      f"{res_tl['test_accuracy']:.2%} test accuracy (best: {best}).")
if META is not None:
    print("RQ4  Accuracy by noise level (custom CNN): "
          + ", ".join(f"{i}: {v:.2%}" for i, v in by_snr['Custom CNN'].items()))
print("\nAll figures saved in", FIG_DIR, "| tables in", TAB_DIR, "| models in", MODEL_DIR)
