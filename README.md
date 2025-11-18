# MNIST ML Pipeline with Prefect Orchestration

A production-ready machine learning pipeline for MNIST digit classification, featuring workflow orchestration with Prefect, model serving via FastAPI, and containerization with Docker.

## 🚀 Features

- **Prefect Workflow Orchestration**: Automated training and evaluation flows with logging and monitoring
- **FastAPI REST Service**: High-performance model serving with automatic API documentation
- **Docker Support**: Containerized deployment for consistent environments
- **CNN Model**: Deep learning model trained on the MNIST dataset
- **Batch Evaluation**: Automated model evaluation with performance metrics

## 📁 Project Structure

```
├── app/
│   └── app.py                          # FastAPI service for predictions and evaluation
├── flows/
│   └── evaluation_flow.py              # Prefect evaluation workflow
├── notebooks/
│   └── mnist_prefect_training.ipynb    # Training notebook with Prefect flow
├── models/                             # Trained model artifacts (generated)
├── data/                               # Evaluation datasets (generated)
├── assets/                             # Screenshots and documentation
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Container configuration
└── README.md                           # This file
```

## 🛠️ Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Docker (optional, for containerized deployment)

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ankit8453/mnist-ml-pipeline3
cd mnist-ml-pipeline3
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 🎯 Usage Guide

### Step 1: Train the Model

1. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Navigate to `notebooks/mnist_prefect_training.ipynb`

3. Run all cells in the notebook

4. The training flow will:
   - Load and preprocess the MNIST dataset
   - Train a CNN model
   - Save the model to `models/mnist_cnn.h5`
   - Generate metrics in `models/mnist_training_metrics.json`

**Note:** Ensure this step completes successfully before proceeding to model serving.

### Step 2: Start the FastAPI Service

Launch the API server:

```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

Access the interactive API documentation at: `http://localhost:8000/docs`

#### API Endpoints

- **POST `/predict`**: Predict digits from image arrays
  - Input: JSON with `images` field containing 28×28 pixel arrays
  - Output: Predictions with class probabilities

- **POST `/evaluate`**: Evaluate model on a batch
  - Input: `.npz` file with `images` and `labels` arrays
  - Output: Accuracy, classification report, and confusion matrix

### Step 3: Run Evaluation Flow

With the FastAPI service running, execute the evaluation flow:

```bash
python flows/evaluation_flow.py
```

This flow will:
1. Create a test batch from MNIST test data
2. Save it as `data/mnist_eval_batch.npz`
3. POST the batch to the `/evaluate` endpoint
4. Log accuracy and confusion matrix results

## 🐳 Docker Deployment

### Build the Image

```bash
docker build -t mnist-service .
```

### Run the Container

**Windows:**
```bash
docker run --rm -p 8000:8000 -v %cd%/models:/app/models mnist-service
```

**Linux/macOS:**
```bash
docker run --rm -p 8000:8000 -v $(pwd)/models:/app/models mnist-service
```

The volume mount (`-v`) allows the container to access models trained on your host machine.

## 🔧 Advanced Usage

### Prefect Deployment (Optional)

Register the flow with Prefect for scheduling:

```bash
prefect deployment build notebooks/mnist_prefect_training.ipynb:train_mnist_flow -n mnist-train
prefect agent start -q default
```

### Headless Notebook Execution

Execute the training notebook without the Jupyter interface:

```bash
jupyter nbconvert --to notebook --execute notebooks/mnist_prefect_training.ipynb --output mnist_prefect_training_executed.ipynb
```

### Custom Evaluation Endpoint

Run evaluation against a remote server:

```bash
python flows/evaluation_flow.py --endpoint https://your-server.com/evaluate
```

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Model file not found error** | Run the training notebook first to generate `models/mnist_cnn.h5` |
| **Port 8000 already in use** | Stop other services or use a different port: `uvicorn app.app:app --port 8001` |
| **GPU unavailable warning** | The project uses TensorFlow CPU by default; GPU is not required |
| **Docker image too large** | Consider using a multi-stage build or TensorFlow-slim base image |
| **Module import errors** | Ensure virtual environment is activated and dependencies are installed |

## 📊 Model Performance

The CNN model achieves approximately **98-99% accuracy** on the MNIST test set. Detailed metrics are saved in `models/mnist_training_metrics.json` after training.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🔗 Resources

- [Prefect Documentation](https://docs.prefect.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)


