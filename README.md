# Annual Income Prediction

A machine-learning project that predicts whether an individual's annual income is **above $50,000** using demographic and employment-related features from the UCI Adult (Census Income) dataset.

The project includes a scikit-learn training pipeline and a FastAPI service for serving predictions through a REST endpoint and interactive Swagger UI.

> **Important:** This is an educational machine-learning project. Predictions are estimates based on a historical dataset; they should not be used for employment, lending, insurance, or other consequential decisions.

## Features

- Loads and cleans the Adult Census Income dataset.
- Normalizes the two income labels (`<=50K` and `>50K`), including variants with trailing periods.
- Handles missing numerical and categorical values with scikit-learn imputers.
- One-hot encodes categorical features and ignores unseen categories at inference time.
- Compares Random Forest and Extra Trees classifiers using stratified cross-validation and F1 score.
- Evaluates the selected model on a held-out test set.
- Saves the fitted preprocessing/model pipeline, label encoder, metadata, evaluation metrics, and diagnostic plots.
- Exposes prediction, health, and model metadata endpoints through FastAPI.

## Project structure

```text
annual_income_predictions/
├── app/
│   └── main.py                   # FastAPI application
├── data/
│   └── adult.csv                 # Dataset (download separately; not committed)
├── models/
│   ├── adult_income_model.joblib # Generated trained pipeline
│   ├── label_encoder.joblib      # Generated target encoder
│   └── model_metadata.json       # Model feature/label metadata
├── results/
│   ├── evaluation.json           # Held-out evaluation metrics
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
├── train/
│   ├── load_data.py              # Dataset loader
│   └── train_model.py            # Training and evaluation script
├── requirements.txt
└── README.md
```

The `.joblib` files and CSV data are intentionally excluded from Git. Generate the model artifacts locally by following the setup instructions.

## Requirements

- Python 3.11 or newer is recommended.
- pip
- The Adult Census Income dataset saved locally as `data/adult.csv`.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/didar-ali-deed/annual_income_predictions.git
cd annual_income_predictions
```

Create and activate a virtual environment.

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset setup

1. Download the **Adult** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult).
2. Prepare a single CSV file named `adult.csv`.
3. Place it at `data/adult.csv` in the project root.

The loader in `train/load_data.py` reads this exact path. The CSV must contain the 14 Adult input columns and the target column named `income`. The target values should represent the two classes `<=50K` and `>50K`; the training script also handles the common trailing-period variants.

Expected target column:

```text
income
<=50K
>50K
```

Make sure the CSV has a header row and uses the original Adult feature names, including hyphens such as `education-num`, `marital-status`, and `hours-per-week`.

## Train the model

Run from the repository root:

```bash
python -m train.train_model
```

The training script:
1. Loads and cleans the dataset.
2. Splits the data into stratified training and test sets.
3. Compares Random Forest and Extra Trees using stratified 3-fold cross-validation with F1 scoring.
4. Fits the selected pipeline on the training split.
5. Evaluates it on the held-out test split.
6. Writes model artifacts and evaluation outputs.

Generated files:

| File | Description |
|---|---|
| `models/adult_income_model.joblib` | Fitted preprocessing and classification pipeline |
| `models/label_encoder.joblib` | Encoder used to map numeric predictions back to income labels |
| `models/model_metadata.json` | Feature order, target labels, and model information |
| `results/evaluation.json` | Metrics, classification report, cross-validation results, and confusion matrix values |
| `results/confusion_matrix.png` | Confusion matrix visualization |
| `results/roc_curve.png` | ROC curve |
| `results/precision_recall_curve.png` | Precision-recall curve |

The FastAPI application expects these generated model files to exist before it can serve predictions.

## Run the API

From the repository root, start the development server:

```bash
uvicorn app.main:app --reload
```

The server runs at:

- API root: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health: http://127.0.0.1:8000/health
- Model metadata: http://127.0.0.1:8000/metadata

If the model artifacts are missing, the API can start in a degraded state, but `POST /predict` will return HTTP 503. Run the training command above and restart the API.

## Make a prediction

Send a JSON request to `POST /predict`. The field names below match the original Adult dataset columns.

**Example request:**

```json
{
  "age": 38,
  "workclass": "Private",
  "fnlwgt": 215646,
  "education": "Bachelors",
  "education-num": 13,
  "marital-status": "Married-civ-spouse",
  "occupation": "Exec-managerial",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital-gain": 0,
  "capital-loss": 0,
  "hours-per-week": 45,
  "native-country": "United-States"
}
```

**Example response shape** (values are illustrative, not a measured prediction):

```json
{
  "prediction": ">50K",
  "prediction_encoded": 1,
  "is_above_50k": true,
  "positive_class": ">50K",
  "positive_class_probability": 0.82,
  "confidence": 0.82,
  "probabilities": {
    "<=50K": 0.18,
    ">50K": 0.82
  },
  "model": "RandomForest"
}
```

The actual prediction and probabilities depend on the trained model. You can test the endpoint directly in Swagger UI: open `/docs`, expand `POST /predict`, select **Try it out**, enter the request JSON, and select **Execute**.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API name, version, and documentation links |
| `GET` | `/health` | Reports whether model artifacts loaded |
| `GET` | `/metadata` | Returns model name, target classes, and expected input features |
| `POST` | `/predict` | Predicts the income class and returns class probabilities |

## Input features

The prediction endpoint expects these 14 features:

| Feature | Type | Example |
|---|---|---|
| `age` | Integer | `38` |
| `workclass` | String | `Private` |
| `fnlwgt` | Integer | `215646` |
| `education` | String | `Bachelors` |
| `education-num` | Integer | `13` |
| `marital-status` | String | `Married-civ-spouse` |
| `occupation` | String | `Exec-managerial` |
| `relationship` | String | `Husband` |
| `race` | String | `White` |
| `sex` | String | `Male` |
| `capital-gain` | Integer | `0` |
| `capital-loss` | Integer | `0` |
| `hours-per-week` | Integer | `45` |
| `native-country` | String | `United-States` |

Categorical fields may be sent as `null` when unavailable. Empty strings and the Adult dataset's `?` missing-value marker are treated as missing values. Numeric fields must be non-negative integers.

## Evaluation

The training script selects a model using mean cross-validation F1 score, then reports held-out test-set accuracy, precision, recall, F1 score, and ROC-AUC. It also saves a classification report and diagnostic plots under `results/`.

Do not interpret a single metric as proof that the model is reliable. Review class-level precision and recall, the confusion matrix, dataset limitations, and performance on data representative of the intended use.

## Reproducibility and limitations

- The training script uses a fixed random seed (`42`) for the train/test split, cross-validation shuffling, and model estimators.
- The saved scikit-learn pipeline performs preprocessing at prediction time; API callers should submit raw feature values, not one-hot encoded values.
- Model artifacts are generated locally and are not included in the repository. Train the model again when changing the dataset or training code.
- The Adult dataset is historical and reflects social and demographic patterns in its source population. It may contain sampling, measurement, and representation biases. Model output is not a causal explanation or a verified statement about an individual's income.

## License

No license is specified in this repository. Unless a license is added, the code is not explicitly granted for reuse, redistribution, or modification.
