# Spam Email Detection – MLOps Project

A machine learning project that classifies emails as spam or ham using TF-IDF and Linear Support Vector Machine (SVM). The trained model is deployed through FastAPI, containerized using Docker, and monitored using Prometheus and Grafana.

## Project Overview

This project covers the complete machine learning workflow:

1. Dataset inspection and preprocessing.
2. Feature extraction using TF-IDF.
3. Model training, hyperparameter tuning and comparison.
4. Model evaluation and selection.
5. REST API development using FastAPI.
6. Docker containerization and deployment.
7. Application metrics collection using Prometheus and visualization using Grafana.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.13 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Feature Extraction | TF-IDF |
| Model Algorithms | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Model Serving | FastAPI, Uvicorn |
| API Testing | Pytest, FastAPI TestClient |
| Containerization | Docker, Docker Compose |
| Monitoring | Prometheus |
| Visualization | Grafana |
| Version Control | Git, GitHub |

## Project Structure

```text
Spam-Email-Detection-MLOps/
│
├── api/
│   ├── main.py
│   ├── inference.py
│   └── schemas.py
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── spam_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── model_config.json
│   ├── evaluation_results.json
│   ├── comparison_table.csv
│   ├── cv_results.csv
│   ├── training_log.txt
│   ├── figures/
│   └── previous_search/
│
├── src/
│   ├── inspect_dataset.py
│   ├── preprocess.py
│   ├── train.py
│   └── model.py
│
├── tests/
│
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── prometheus.yml
├── requirements.txt
├── requirements-api.txt
└── README.md
```

*Note: The structure shows the main project files and directories. Additional files may exist in individual folders.*

---

## Phase 1: Dataset Inspection

### Dataset

**Enron-Spam** (Metsis, Androutsopoulos and Paliouras, 2006), as packaged in:

https://github.com/MWiechmann/enron_spam_data

- Download used: `enron_spam_data.zip` from the `master` branch of the repository.
- Saved to: `dataset/raw/enron_spam_data.zip`.
- The archive passes an integrity test.
- SHA-256: `e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634`
- The ZIP contains `enron_spam_data.csv`, extracted to `dataset/raw/`.

**Original source:** The repository README cites Metsis et al., "Spam Filtering with Naive Bayes – Which Naive Bayes?" (CEAS 2006), and links the original data at aueb.gr. That site was not reachable from the development environment, so the original download was not checked directly.

**Licence:** The repository's `LICENSE` file is GPL-3.0. That licence covers software and other kinds of works in general and does not mention the dataset. The licence terms of the original Enron-Spam data have not been verified and should be checked on the original site before the report is submitted.

### Dataset Structure

| Column | Description |
|---|---|
| Message ID | Integer row ID (unique) |
| Subject | Email subject (may be empty) |
| Message | Email body (may be empty) |
| Spam/Ham | Target label: `spam` or `ham` |
| Date | Date in YYYY-MM-DD format |

**Input features:** `Subject` and `Message`.

**Target label:** `Spam/Ham`.

Dataset inspection is performed using:

```bash
python -m src.inspect_dataset
```

The inspection report is saved to:

`dataset/processed/inspection_report.txt`

This report is the source of the dataset inspection numbers used in the project documentation.

---

## Phase 2: Preprocessing and Subject Merging

Run the preprocessing module:

```bash
python -m src.preprocess
```

The raw CSV is only read and is never modified.

### Preprocessing Steps

1. **Empty records:** Records where both Subject and Message are empty are excluded (51 records). A record with only one of the two fields is kept.

2. **Duplicate groups:** Emails are grouped when their message body is the same after lowercasing and collapsing spaces. Emails with an empty body are grouped by subject.

3. **Conflicting labels:** If a group has both spam and ham labels, the whole group is excluded. No label is picked at random. One group containing three records had the body `hi`.

4. **Same-label groups are merged:** The body is kept once. The distinct subject lines of all group members are placed before it, separated by ` | `, with the first spelling kept.

   Example:

   `meet local women | 19 and readyyet | ... | <body>`

   This preserves subject information because words such as "verification" or "your order details" can be useful spam signals.

5. **Text handling:** Only whitespace is tidied. Case, punctuation and symbols are preserved.

6. **Train-test split:** Stratified 80/20 split with `random_state=42`. Each duplicate group is represented by one record, so its emails cannot be split across training and test sets.

7. **Verification:** The saved files are checked against the raw data. Checks include record accounting, duplicate groups across splits, conflicting labels, subject presence, body placement and consistency between report numbers and CSV files.

Every removed or merged record appears in:

`dataset/processed/removed_records.csv`

The file records the reason and, for merged copies, the Message ID of the kept record.

---

## Phase 3: Model Training and Comparison

Run model training:

```bash
python -m src.train
```

The training process takes approximately 10 minutes on 2 CPU cores. Outputs are saved in the `models/` directory.

### Model Pipeline

Each model is implemented as a scikit-learn Pipeline consisting of:

1. TF-IDF vectorizer.
2. Classification algorithm.

The vectorizer is fitted only on the data used to train each model.

During cross-validation, each fold gets its own vectorizer, preventing validation text from leaking into training.

The test set is transformed using the fitted pipeline and is never used to fit the vectorizer.

### Algorithms and Selection

| Algorithm | Reason for selection |
|---|---|
| Multinomial Naive Bayes | Fast baseline that works well with word-count-based text features |
| Logistic Regression | Explainable linear classification algorithm |
| Linear SVM | Effective for high-dimensional text classification |

### Hyperparameter Search

Cross-validation is performed on the training set using five stratified folds.

This is search version 2 (`SEARCH_VERSION = 2` in `src/model.py`).

**TF-IDF parameters:**

- N-grams: `(1,1)` or `(1,2)`.
- Maximum features: 20,000, 50,000 or 100,000.
- Fixed parameters: `min_df=2`, `sublinear_tf=True`.

**Classifier parameters:**

| Algorithm | Parameter | Values |
|---|---|---|
| Multinomial Naive Bayes | alpha | 0.1, 0.5, 1.0 |
| Logistic Regression | C | 0.1, 1.0, 10.0, 100.0 |
| Linear SVM | C | 0.1, 1.0, 10.0, 100.0 |

### Search History

- Version 1 used maximum features of 20,000 and 50,000, with C values up to 10.
- Version 1 selected Linear SVM with C=10, max_features=50,000 and n-gram `(1,2)`.
- Its files are kept in `models/previous_search/`.
- Version 2 extended maximum features to 100,000 and C values to 100.
- Version 2 again selected Linear SVM with the same settings.
- `models/search_comparison.csv` compares the two searches.

**Test-set evaluation note:** The test set was evaluated during the initial comparison (version 1). Version 2 test numbers are a second look at the same test set. They are not an unbiased estimate of performance on unseen email. Neither search used the test set to choose hyperparameters.

### Model Selection Rule

The algorithm whose best configuration has the highest mean cross-validated macro-F1 score on the training set is selected.

- Macro-F1 is the selection metric.
- Accuracy is also recorded.
- The test set is not used for hyperparameter selection or tuning.

After selection, each algorithm's best configuration is evaluated on the test set for the comparison table. This evaluation does not change the selection.

### Generated Model Files

| File | Description |
|---|---|
| `models/spam_model.pkl` | Selected classifier saved using joblib |
| `models/tfidf_vectorizer.pkl` | TF-IDF vectorizer fitted on training data |
| `models/model_config.json` | Selected settings, search space, CV setup and versions |
| `models/evaluation_results.json` | CV summaries, test metrics, confusion matrices and timings |
| `models/comparison_table.csv` | Model comparison results |
| `models/cv_results.csv` | Cross-validation candidate results |
| `models/figures/` | Model comparison, confusion matrix and per-class performance figures |
| `models/training_log.txt` | Console output of the training run |

### Model Tests

```bash
python -m pytest -q tests/test_model.py
```

---

## Phase 4: API – Model Serving

FastAPI is used to serve the trained spam classification model.

The API loads the saved classifier:

- `models/spam_model.pkl`
- `models/tfidf_vectorizer.pkl`

The model and vectorizer are loaded when the application starts. The API does not retrain the model.

### Run the API

From the project root:

```bash
uvicorn api.main:app --reload
```

Open the Swagger UI:

http://127.0.0.1:8000/docs

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Classifies an email as spam or ham |
| GET | `/health` | Checks API and model readiness |
| GET | `/metrics` | Exposes application metrics for Prometheus |

The `/metrics` endpoint is excluded from the Swagger schema.

### Example Prediction Request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "content-type: application/json" \
  -d '{"subject": "Project meeting", "message": "Agenda for Thursday is attached."}'
```

Example response:

```json
{
  "prediction": "ham",
  "is_spam": false,
  "model": "LinearSVC",
  "execution_time_ms": 0.933
}
```

The execution time shown is an example response value.

### Input Validation

- Send `subject`, `message`, or both.
- Both fields are optional individually.
- At least one field must contain text.
- Empty or spaces-only input returns HTTP 422.
- Unknown fields return HTTP 422.
- Input values must be strings.
- Subject limit: 1,000 characters.
- Message limit: 250,000 characters.

The message limit covers the longest training email (228,369 characters).

### Text Handling

The API builds input text using the same representation as the training process.

Each part is cleaned of extra whitespace and joined using:

` | `

Case and symbols are preserved.

A test checks this representation against the saved training data.

### HTTP Status Codes

| Status | Description |
|---|---|
| 200 | Prediction successful or health check reports readiness |
| 422 | Invalid input, such as empty fields, incorrect type, unknown field, excessive length or invalid JSON |
| 500 | Unexpected prediction error; details are written to the server log |
| 503 | Model is unavailable or could not be loaded |

If the model files are missing or corrupt, the API can still start. The `/health` endpoint reports the problem, and `/predict` returns HTTP 503.

### API Tests

```bash
python -m pytest -q tests/test_api.py tests/test_inference.py
```

The API tests use FastAPI's TestClient, so a separate running server is not required.

---

## Phase 5: Docker Containerization

Docker is used to package the FastAPI application, trained model files and runtime dependencies into a container.

The dataset, tests and development files are excluded using `.dockerignore`.

### Docker Files

| File | Purpose |
|---|---|
| `Dockerfile` | Defines the API container image |
| `.dockerignore` | Excludes unnecessary files from the image |
| `requirements-api.txt` | Contains pinned runtime dependencies |

### Build the Docker Image

From the project root, with Docker Desktop or Docker Engine running:

```powershell
docker build -t spam-api .
```

### Run the Container

```powershell
docker run -d --name spam-api -p 8000:8000 spam-api
```

### Container Verification Commands

```powershell
curl http://127.0.0.1:8000/health

docker ps

docker inspect --format '{{.State.Health.Status}}' spam-api

docker logs spam-api
```

Open the Swagger UI:

http://127.0.0.1:8000/docs

### Stop and Remove the Container

```powershell
docker stop spam-api
docker rm spam-api
```

### Container Configuration

- The API runs as a non-root user named `appuser`.
- The container uses Python 3.13.
- Uvicorn listens on `0.0.0.0:8000`.
- A health check calls `/health` every 30 seconds.
- The health check reports `unhealthy` if the API is down or the model is not loaded.

### Verification Status

The Docker image was successfully built locally.

The FastAPI, Prometheus and Grafana services were started using Docker Compose. The API health endpoint, Prometheus metrics collection and Grafana-Prometheus connection were verified.

---

## Phase 6: Monitoring with Prometheus and Grafana

Prometheus and Grafana are used to monitor the deployed spam classification API.

### Prometheus

Prometheus collects application metrics from the FastAPI `/metrics` endpoint.

The application uses the Prometheus Python client to define and expose metrics.

### Application Metrics

| Metric | Description |
|---|---|
| `http_requests_total` | Total HTTP requests grouped by method, endpoint and HTTP status |
| `http_request_duration_seconds` | HTTP request processing time |
| `spam_predictions_total` | Total number of successful spam predictions |
| `ham_predictions_total` | Total number of successful ham predictions |

**Request monitoring:**

- Middleware records HTTP request counts.
- Request latency is measured using `perf_counter()`.
- HTTP requests are grouped by method, endpoint and status code.
- Requests to `/metrics` are excluded from normal request counting.

**Prediction monitoring:**

- The spam counter increases after a successful spam prediction.
- The ham counter increases after a successful ham prediction.
- Failed predictions do not increment either prediction counter.

### Grafana

Grafana is used to visualize metrics collected by Prometheus.

Prometheus is configured as the Grafana data source.

The collected metrics can be used to build dashboard panels for:

- Total API requests.
- Spam and ham prediction counts.
- API request rate.
- Request processing latency.
- HTTP error rate using HTTP status codes.
- Prediction activity over time.

### Docker Compose Deployment

Docker Compose manages the three application services.

| Service | Purpose | Port |
|---|---|---|
| `spam-api` | FastAPI model serving | 8000 |
| `prometheus` | Metrics collection | 9090 |
| `grafana` | Metrics visualization | 3000 |

The services are configured in `docker-compose.yml`.

Prometheus configuration is stored in `prometheus.yml`.

### Start All Services

From the project root:

```powershell
docker compose up -d --build
```

### Access the Services

| Service | URL |
|---|---|
| FastAPI Swagger UI | http://localhost:8000/docs |
| FastAPI health | http://localhost:8000/health |
| FastAPI metrics | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Docker Compose Commands

Check service status:

```powershell
docker compose ps
```

View service logs:

```powershell
docker compose logs --tail 50
```

Stop all services:

```powershell
docker compose down
```

Prometheus and Grafana use named Docker volumes to retain stored data across container restarts.

To stop the services and delete their stored volumes:

```powershell
docker compose down -v
```

**Note:** The `-v` option permanently removes the Compose-managed Prometheus and Grafana volume data.

---

## Setup and Execution

### Requirements

- Python 3.13
- Docker Desktop or Docker Engine
- Git
- Internet connection for downloading Python dependencies and Docker images

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Spam-Email-Detection-MLOps
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with the actual repository URL.

### Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

The pinned versions in `requirements.txt` were used for development and testing on Python 3.13.

The model was saved with scikit-learn 1.9.1. Keep that version when loading the saved model files.

### Project Commands

Inspect the dataset:

```bash
python -m src.inspect_dataset
```

Preprocess the dataset:

```bash
python -m src.preprocess
```

Train and compare models:

```bash
python -m src.train
```

Run all tests:

```bash
python -m pytest -q
```

Start the API:

```bash
uvicorn api.main:app --reload
```

Start the Docker Compose deployment:

```powershell
docker compose up -d --build
```

The dataset is read from `dataset/raw/enron_spam_data.csv` by default.

**Note:** The trained model files must be available in `models/` before starting the API or building the Docker image.

---

## Limitations

### 1. Training Text vs API Input

During Phase 2, emails sharing the same body and label were merged into one training record.

The merged record retains every distinct subject followed by the body once, joined with ` | `.

A real API request normally contains one subject, so its text representation differs from some merged training records.

| | Training representation | Typical API representation |
|---|---|---|
| Normal email | `subject \| body` | `subject \| body` |
| Merged email | `subject 1 \| subject 2 \| ... \| subject N \| body` | `subject \| body` |

### Real Examples

The following examples are taken from the processed data and the API text builder.

**Normal training record – Message ID 1:**

`vastar resources , inc . | gary , production from the high island larger block a - 1 ...`

**Merged training record – Message ID 3888:**

This record contains 61 distinct subjects followed by the body.

`meet local women | 19 and readyyet | satisfy her nj 2 w | growth is good | just got out of school | young wifes | as hard as you can and she still wants more | ...`

Sixty more subject lines follow before the body, `click here to be removed`.

**Matching API request:**

```json
{
  "subject": "meet local women",
  "message": "click here to be removed"
}
```

The API sends this text to the model:

`meet local women | click here to be removed`

### How Much of the Training Data Is Affected?

Measured on the Phase 2 output:

- 317 of 29,628 final records (1.07%) contain two or more distinct subjects.
- 254 are in the training split.
- 63 are in the test split (1.06% of the test split).
- The largest record contains 61 distinct subjects.

Most training records (about 99%) contain one subject, similar to a typical API request.

### Why This Is a Limitation

Keeping the subjects was a deliberate choice because words such as "verification" and "your order details" can provide useful spam signals.

The trade-off is that the model saw some multi-subject texts during training, while most real API requests will contain only one subject.

### Possible Effect on Predictions

The impact has not been measured.

- Subject words from large spam campaigns appear in merged records, so the model may have learned some subject phrasing from those records.
- TF-IDF weights are normalized per email, so a single-subject email can have a different feature representation from a merged record containing multiple subjects.
- The reported test metrics include the 63 multi-subject test records and do not isolate single-subject requests.
- The project does not claim that merging improved or reduced accuracy for single-subject requests.

### What the Tests Verify

`tests/test_representation.py` rebuilds the training text for a normal record and a merged record from the raw emails and compares each representation exactly.

It also checks that a one-subject API request has a different representation from the merged training text.

These tests verify text representation. They do not measure prediction accuracy.

### Possible Follow-up Work

A future evaluation could measure model performance separately on single-subject and multi-subject test emails.

If a significant difference is observed, possible approaches include training with one subject per record or evaluating with a single-subject split.

These changes would require a separate review and experiment.

### 2. Other Limitations

- Near-duplicates that differ beyond case and spacing are not detected during preprocessing.
- The test set was evaluated during the initial model comparison.
- The API accepts text only. It does not process HTML formatting or email attachments.
- The model is designed for the language patterns represented in the training data.
- The saved model uses scikit-learn 1.9.1.

---

## Future Improvements

- Evaluate the model on additional unseen email datasets.
- Measure performance separately for single-subject and multi-subject emails.
- Explore additional text preprocessing and feature extraction approaches.
- Add authentication and rate limiting to the API.
- Improve monitoring dashboards and alerting.
- Add automated model retraining and deployment workflows.

---

## Author

**Spam Email Detection – MLOps Project**

Developed as an academic machine learning and MLOps project.