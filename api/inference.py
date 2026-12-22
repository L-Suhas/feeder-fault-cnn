"""
inference.py
------------
All the machine-learning logic used by the API, kept separate from the web
routes in main.py:

* simulate a new feeder event (re-uses src/generate_dataset.py)
* turn it into a spectrogram image (re-uses src/make_images.py)
* load the trained custom CNN and predict the class
* compute a Grad-CAM heatmap that shows where the CNN looked
* convert everything into JSON-friendly Python types for the frontend
"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # project root
sys.path.insert(0, str(ROOT / "src"))               # so we can import our scripts

from generate_dataset import CLASSES, T, simulate_event   # noqa: E402
from make_images import IMG_SIZE, signals_to_images        # noqa: E402

MODEL_PATH = ROOT / "models" / "custom_cnn.keras"

PRETTY = {
    "normal": "Normal operation",
    "load_increase": "Load increase",
    "load_decrease": "Load decrease",
    "fault_slg": "Single-line-to-ground fault",
    "fault_ll": "Line-to-line fault",
    "fault_3ph": "Three-phase fault",
}
GROUP = {"normal": "normal", "load_increase": "load change", "load_decrease": "load change",
         "fault_slg": "fault", "fault_ll": "fault", "fault_3ph": "fault"}

_model = None   # loaded once, on the first request that needs it


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def get_model():
    """Load the trained Keras model once and keep it in memory."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Download custom_cnn.keras from the "
                "Kaggle notebook output into the models/ folder.")
        import keras                                 # imported here: TensorFlow is slow to load
        _model = keras.models.load_model(MODEL_PATH)
    return _model


def grad_cam(model, img, class_idx, layer_name="last_conv"):
    """Grad-CAM heatmap (128 x 128, values 0-1) for one image and one class."""
    import keras
    import tensorflow as tf

    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))           # importance of each feature map
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0]
    return cam.numpy()


def predict(img):
    """Run the CNN on one uint8 image (128, 128, 3) and return a JSON-ready dict."""
    model = get_model()
    prob = model.predict(img[None].astype("float32"), verbose=0)[0]
    k = int(np.argmax(prob))
    cam = grad_cam(model, img, k)
    label = CLASSES[k]
    return {
        "label": label,
        "label_pretty": PRETTY[label],
        "group": GROUP[label],
        "confidence": float(prob[k]),
        "probabilities": [{"class": c, "pretty": PRETTY[c], "group": GROUP[c],
                           "prob": float(p)} for c, p in zip(CLASSES, prob)],
        "gradcam_png": png_base64(overlay(img, cam)),
    }


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def overlay(img, cam, alpha=0.45):
    """Blend a jet-coloured heatmap over the image (both 128 x 128)."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    out = (1 - alpha) * img.astype("float32") + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def png_base64(img, scale=2):
    """uint8 image -> base64 PNG string (upscaled for display, no smoothing)."""
    pil = Image.fromarray(img)
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def image_from_upload(data: bytes):
    """Uploaded file bytes -> uint8 RGB image (128, 128, 3)."""
    pil = Image.open(io.BytesIO(data)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.array(pil, dtype=np.uint8)


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def simulate(event_type, seed=None):
    """Simulate one event of the chosen class; returns signals, image and metadata."""
    if event_type not in CLASSES:
        raise ValueError(f"event_type must be one of {CLASSES}")
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 1_000_000))
    rng = np.random.default_rng(seed)
    x, meta = simulate_event(rng, CLASSES.index(event_type))   # x: (3 sensors, 3 phases, 640)
    img = signals_to_images(x[None])[0]
    return {"seed": seed, "signals": x, "image": img, "meta": clean_meta(meta)}


def signals_json(x, step=2):
    """Signals -> {time_ms, sensors:[{name, a, b, c}]}, every 2nd point to keep it light."""
    names = ["S1 substation", "S2 mid-feeder", "S3 feeder end"]
    return {
        "time_ms": [round(float(t) * 1000, 2) for t in T[::step]],
        "sensors": [{"name": names[s],
                     **{ph: [round(float(v), 1) for v in x[s, p, ::step]]
                        for p, ph in enumerate("abc")}}
                    for s in range(x.shape[0])],
    }


def clean_meta(meta):
    """numpy types / NaN -> plain Python types that JSON can carry."""
    out = {}
    for k, v in meta.items():
        if isinstance(v, (np.floating, float)):
            out[k] = None if np.isnan(v) else float(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out
