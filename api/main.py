"""
main.py
-------
FastAPI backend for the feeder fault detector frontend.

Run from the project root:

    uvicorn api.main:app --reload --port 8000

Then open http://localhost:8000/docs to try every endpoint in the browser.

Endpoints
---------
GET  /api/health     model status and the list of classes
POST /api/simulate   simulate a new event of a chosen type and classify it
POST /api/predict    classify an uploaded spectrogram image (PNG/JPG)
"""

from typing import Optional

import traceback

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import inference

app = FastAPI(title="Feeder Fault Detector API", version="1.0")

# Allow the React dev server (Vite, port 5173) to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimulateRequest(BaseModel):
    event_type: str                 # one of the 6 class names, e.g. "fault_3ph"
    seed: Optional[int] = None      # same seed -> same event; empty -> random


@app.get("/api/health")
def health():
    model_found = inference.MODEL_PATH.exists()
    return {
        "status": "ok",
        "model_found": model_found,
        "classes": [{"class": c, "pretty": inference.PRETTY[c], "group": inference.GROUP[c]}
                    for c in inference.CLASSES],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    try:
        sim = inference.simulate(req.event_type, req.seed)
        prediction = inference.predict(sim["image"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        traceback.print_exc()   # full details in the uvicorn terminal
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return {
        "seed": sim["seed"],
        "true_label": req.event_type,
        "true_pretty": inference.PRETTY[req.event_type],
        "meta": sim["meta"],
        "signals": inference.signals_json(sim["signals"]),
        "image_png": inference.png_base64(sim["image"]),
        "prediction": prediction,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        img = inference.image_from_upload(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image. Upload a PNG or JPG.")
    try:
        prediction = inference.predict(img)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return {
        "filename": file.filename,
        "image_png": inference.png_base64(img),
        "prediction": prediction,
    }
