# Architecture Report – Assignment 3

## 1. Overview
The project delivers an end-to-end MNIST workflow:
1. **Prefect Training Flow (Notebook):** Builds, trains, and evaluates a CNN, then persists `mnist_cnn.h5` plus metrics.
2. **FastAPI Service:** Loads the trained model to expose `/predict` and `/evaluate`.
3. **Prefect Evaluation Flow:** Packages MNIST batches into `.npz` files and sends them to the API for continuous monitoring.
4. **Docker Image:** Containerizes the FastAPI layer with all dependencies for reproducible deployment.

## 2. Training Flow
- Implemented in `notebooks/mnist_prefect_training.ipynb` to meet the “use notebook” requirement.
- Prefect tasks:
  - `load_mnist_data` → downloads MNIST.
  - `preprocess_data` → normalizes, adds channel dim, and creates a validation split.
  - `train_cnn_model` → builds a 2-block ConvNet (Conv→Pool→Dropout) and saves `models/mnist_cnn.h5`.
  - `evaluate_saved_model` → reloads the artifact for a clean test evaluation.
  - `persist_training_metadata` → stores metrics + history in JSON for later auditing.
- Flow output includes paths to artifacts so downstream pieces can locate the model without hard-coded assumptions.

## 3. Serving Layer
- `app/app.py` centralizes FastAPI, preprocessing utilities, and Keras model caching.
- `/predict` expects a batch of 28×28 grayscale images (normalized internally) and returns class IDs + softmax probabilities.
- `/evaluate` accepts an `.npz` upload (`images`, `labels`) and returns loss, accuracy, confusion matrix, and the per-class classification report.
- Startup event warms the model for lower first-request latency; `/health` endpoint offers a simple readiness probe.

## 4. Evaluation Flow
- `flows/evaluation_flow.py` composes two Prefect tasks: one to save a subset of MNIST test data, another to call the FastAPI `/evaluate` endpoint via HTTP.
- The flow logs accuracy and confusion matrix, making it easy to wire into Prefect deployments/notifications for model drift monitoring.
- `requests` handles the multipart upload; retries are built into the endpoint task with Prefect’s native retry controls.

## 5. Containerization
- Dockerfile is based on `python:3.10-slim`, installs only the libraries required for TensorFlow CPU/Prefect/FastAPI, copies the repo, and launches Uvicorn.
- Bind-mounting `models/` allows seamless refresh of the trained artifact without rebuilding the image; environment variables can point to alternate model paths if needed.

## 6. Observability & Next Steps
- Prefect logs capture metrics for both training and evaluation flows; Prefect Orion UI screenshots should highlight successful runs.
- FastAPI autodocs (`/docs`) provide Swagger screenshots for submission.
- Future improvements: add model versioning (e.g., MLflow or Prefect artifacts), integrate CI for notebook execution, and extend `/evaluate` to push results into monitoring dashboards.


