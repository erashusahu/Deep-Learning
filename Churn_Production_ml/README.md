# Telecom Churn Production Pipeline

This repository demonstrates a full churn prediction workflow that starts with tabular data and ends with a user-facing application.

```
Dataset → Model Training → Saved Model (.joblib) → FastAPI Prediction Service → Docker Container → Cloud Deployment → User Application
```

## 1. Project Structure

```
Churn_Production_ml/
├── Data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/                # Generated after training (model, preprocessor, metadata)
├── notebooks/
│   └── ANN.ipynb          # Initial exploratory training notebook
├── src/
│   ├── training/
│   │   └── train_model.py # Reproducible training entry point (scikit-learn MLP)
│   └── api/
│       └── main.py        # FastAPI inference service
├── user_app/
│   ├── streamlit_app.py   # Simple front-end client
│   └── requirements.txt
├── requirements.txt       # Core training + API dependencies
└── Dockerfile             # Containerizes the FastAPI service
```

## 2. Environment Setup

1. **Python**: 3.10+ (tested on 3.12) with pip.
2. (Optional) Create a virtual environment and activate it.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. (Optional) Install user application deps:
   ```bash
   pip install -r user_app/requirements.txt
   ```

## 3. Training Workflow

Run the training script to generate production-ready artifacts (`churn_mlp_model.joblib`, `churn_preprocessor.pkl`, `feature_columns.json`, and a metrics file):

```bash
python src/training/train_model.py \
  --data-path Data/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --model-dir models
```

Key behaviors:
- Handles preprocessing (numeric scaling + categorical one-hot encoding) via `ColumnTransformer`.
- Trains an scikit-learn `MLPClassifier` and persists it as `churn_mlp_model.joblib`.
- Saves the fitted preprocessing pipeline, feature ordering, and evaluation metrics (accuracy, ROC-AUC, classification report).

## 4. FastAPI Prediction Service

Start the API locally once artifacts exist:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Environment variables:
- `MODEL_DIR`: override model directory (defaults to `models`).
- `PREDICTION_THRESHOLD`: decision threshold for class labels (defaults to 0.5).

Endpoints:
- `GET /health` – readiness probe.
- `POST /predict` – accepts a payload such as:
  ```json
  {
    "threshold": 0.5,
    "customers": [
      {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.3,
        "TotalCharges": 900.5
      }
    ]
  }
  ```

## 5. Dockerization

The provided `Dockerfile` packages the FastAPI app together with the trained artifacts.

Build the container **after** running training (so `models/` exists):
```bash
docker build -t churn-fastapi .
```
Run locally, exposing port 8000 and optionally mounting fresh artifacts:
```bash
# Using bundled artifacts baked at build time
docker run -p 8000:8000 churn-fastapi

# Using updated artifacts via volume mount
docker run -p 8000:8000 -v %cd%\models:/app/models churn-fastapi
```

## 6. Cloud Deployment (Example Steps)

1. **Container Registry**: Push the image to a registry (Docker Hub, AWS ECR, Azure ACR).
   ```bash
   docker tag churn-fastapi <registry>/<namespace>/churn-fastapi:latest
   docker push <registry>/<namespace>/churn-fastapi:latest
   ```
2. **Compute Target**: Deploy to your service of choice.
   - *Azure App Service for Containers*: point the Web App to the registry image, set `WEBSITES_PORT=8000`, and configure `MODEL_DIR` if needed.
   - *AWS ECS / Fargate*: create a task definition referencing the image and expose port 8000 via an Application Load Balancer.
   - *Google Cloud Run*: deploy directly from the container image and set the `PORT` env var to 8000.
3. **Secrets & Config**: use managed secret stores or environment settings to configure thresholds, telemetry keys, etc.
4. **Monitoring**: export FastAPI logs to your cloud logging stack and track `/health` via uptime monitors.

## 7. User Application

A lightweight Streamlit dashboard is located under `user_app/streamlit_app.py`. It lets business users submit customer features and view predicted churn probability + class.

Run it locally:
```bash
streamlit run user_app/streamlit_app.py \
  --server.port 8501
```

Environment variables:
- `CHURN_API_URL` (default `http://localhost:8000/predict`): points the UI to your deployed API endpoint.

## 8. Next Steps / Extensions

- Add model monitoring hooks (e.g., log predictions to a database).
- Automate training with CI/CD (GitHub Actions) and push fresh artifacts to object storage.
- Integrate authentication on the FastAPI layer before exposing publicly.
- Replace Streamlit UI with a production React/Next.js frontend if desired.
