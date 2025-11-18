"""Prefect flow that packages MNIST samples and posts them to the FastAPI service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import requests
import tensorflow as tf
from prefect import flow, get_run_logger, task

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


@task(name="Create evaluation batch")
def create_evaluation_npz(
    batch_size: int = 1000, output_path: Path | None = None
) -> Path:
    logger = get_run_logger()
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_subset = x_test[:batch_size]
    y_subset = y_test[:batch_size]

    x_subset = x_subset.astype("float32")

    destination = output_path or DATA_DIR / "mnist_eval_batch.npz"
    np.savez_compressed(destination, images=x_subset, labels=y_subset)

    logger.info(
        f"Saved evaluation batch to {destination} with {x_subset.shape[0]} samples"
    )
    return destination


@task(name="Invoke evaluation endpoint", retries=3, retry_delay_seconds=5)
def invoke_evaluation_endpoint(endpoint: str, npz_path: Path) -> Dict:
    logger = get_run_logger()
    with npz_path.open("rb") as file_handle:
        files = {"npz_file": (npz_path.name, file_handle, "application/octet-stream")}
        response = requests.post(endpoint, files=files, timeout=120)

    if response.status_code != 200:
        logger.error(f"Evaluation failed: {response.text}")
        response.raise_for_status()

    payload = response.json()
    logger.info(f"Service accuracy: {payload.get('accuracy', 0):.4f}")
    return payload


@flow(name="mnist-evaluation-flow")
def evaluation_flow(
    endpoint: str = "http://localhost:8000/evaluate", batch_size: int = 1000
):
    logger = get_run_logger()
    npz_path = create_evaluation_npz(batch_size=batch_size)
    response = invoke_evaluation_endpoint(endpoint=endpoint, npz_path=npz_path)

    confusion_matrix = response.get("confusion_matrix")
    logger.info(f"Confusion matrix: {json.dumps(confusion_matrix)}")

    return response


if __name__ == "__main__":
    evaluation_flow()

