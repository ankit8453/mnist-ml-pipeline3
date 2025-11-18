"""FastAPI service that serves the trained MNIST CNN model."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator
from sklearn.metrics import classification_report, confusion_matrix

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR.parent / "models" / "mnist_cnn.h5"
MODEL: tf.keras.Model | None = None

app = FastAPI(
    title="MNIST CNN Service",
    version="1.0.0",
    description="Predict and evaluate MNIST digits using a Prefect-trained CNN.",
)


def load_model() -> tf.keras.Model:
    """Load and cache the trained Keras model."""
    global MODEL
    if MODEL is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model file not found at {MODEL_PATH}. Train the model before serving."
            )
        MODEL = tf.keras.models.load_model(MODEL_PATH)
    return MODEL


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Normalize and reshape payload into NHWC format expected by the CNN."""
    arr = np.array(images, dtype="float32")

    if arr.ndim == 1 and arr.size == 28 * 28:
        arr = arr.reshape(1, 28, 28)

    if arr.ndim == 2:
        if arr.shape != (28, 28):
            raise ValueError("Each image must be 28x28 pixels.")
        arr = arr.reshape(1, 28, 28)

    if arr.ndim == 3:
        if arr.shape[1:] != (28, 28):
            raise ValueError("Images must have shape (N, 28, 28).")
        arr = arr[..., np.newaxis]
    elif arr.ndim == 4 and arr.shape[-1] != 1:
        raise ValueError("Channel dimension must be 1 for grayscale images.")

    if arr.max() > 1.0:
        arr /= 255.0

    return arr


class PredictRequest(BaseModel):
    images: List[List[List[float]]] = Field(
        ..., description="List of grayscale images shaped (28, 28)."
    )

    @field_validator("images")
    @classmethod
    def validate_image_shape(cls, value: List[List[List[float]]]):
        arr = np.array(value)
        if arr.ndim != 3 or arr.shape[1:] != (28, 28):
            raise ValueError("Each image must be 28x28 pixels.")
        return value


class PredictResponse(BaseModel):
    predictions: List[int]
    probabilities: List[List[float]]


class EvaluateResponse(BaseModel):
    accuracy: float
    loss: float
    samples: int
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Dict[str, float]]


@app.get("/health", tags=["Health"])
def health_check():
    """Basic health probe."""
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: PredictRequest):
    """Run predictions on a batch of MNIST images."""
    try:
        images = preprocess_images(payload.images)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        model = load_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    probabilities = model.predict(images, verbose=0)
    predictions = probabilities.argmax(axis=1).tolist()
    return PredictResponse(
        predictions=predictions, probabilities=probabilities.tolist()
    )


@app.post("/evaluate", response_model=EvaluateResponse, tags=["Evaluation"])
async def evaluate(npz_file: UploadFile = File(..., description="npz with images/labels")):
    """Evaluate the current model on a labelled dataset pushed via npz file."""
    if not npz_file.filename.endswith(".npz"):
        raise HTTPException(status_code=400, detail="File must have .npz extension.")

    file_bytes = await npz_file.read()

    try:
        with np.load(io.BytesIO(file_bytes)) as data:
            images = data["images"]
            labels = data["labels"]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid NPZ payload.") from exc

    if images.shape[0] != labels.shape[0]:
        raise HTTPException(
            status_code=400, detail="Images and labels must have the same length."
        )

    try:
        model_inputs = preprocess_images(images)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        model = load_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    loss, accuracy = model.evaluate(model_inputs, labels, verbose=0)
    probabilities = model.predict(model_inputs, verbose=0)
    predictions = probabilities.argmax(axis=1)

    report = classification_report(labels, predictions, output_dict=True)
    cm = confusion_matrix(labels, predictions).tolist()

    return EvaluateResponse(
        accuracy=float(accuracy),
        loss=float(loss),
        samples=int(len(labels)),
        confusion_matrix=cm,
        classification_report={
            key: {k: float(v) for k, v in value.items()}
            for key, value in report.items()
            if isinstance(value, dict)
        },
    )


@app.on_event("startup")
def preload_model():
    """Warm up the model so the first request is fast."""
    if MODEL_PATH.exists():
        load_model()

