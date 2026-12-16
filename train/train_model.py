
from pathlib import Path
from datetime import datetime, timezone
import json
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from train.load_data import load

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "adult_income_model.joblib"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

RESULTS_PATH = RESULTS_DIR / "evaluation.json"
CM_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_PATH = RESULTS_DIR / "roc_curve.png"
PR_PATH = RESULTS_DIR / "precision_recall_curve.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3

TARGET = "income"
POSITIVE_LABEL = ">50K"


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\n[1/10] Loading dataset...")

df = load().copy()

print(f"Original dataset shape: {df.shape}")


# ==================================================
# 3. CLEAN DATASET
# ==================================================

print("\n[2/10] Cleaning dataset...")

# Strip whitespace from categorical columns
for col in df.select_dtypes(
    include=["object", "string"]
).columns:

    df[col] = df[col].str.strip()

# Replace missing-value markers
df = df.replace(["?", ""], np.nan)

# Normalize target labels
# Handles UCI Adult train/test label differences.
df[TARGET] = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.rstrip(".")
)

# Remove missing targets
df = df.dropna(subset=[TARGET])

# Validate target labels
expected_classes = {"<=50K", ">50K"}

actual_classes = set(df[TARGET].unique())

if actual_classes != expected_classes:

    raise ValueError(
        f"Unexpected target classes: {actual_classes}"
    )

print(f"Cleaned dataset shape: {df.shape}")
print(f"Target distribution:\n{df[TARGET].value_counts()}")


# ==================================================
# 4. FEATURES AND TARGET
# ==================================================

print("\n[3/10] Separating features and target...")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str)

# Encode target
label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

if len(label_encoder.classes_) != 2:
    raise ValueError("Expected exactly two target classes.")

if POSITIVE_LABEL not in label_encoder.classes_:
    raise ValueError("Positive class not found.")

positive_class = int(
    np.where(
        label_encoder.classes_ == POSITIVE_LABEL
    )[0][0]
)

print("\nTarget classes:")

for index, label in enumerate(label_encoder.classes_):
    print(f"{index}: {label}")


# ==================================================
# 5. IDENTIFY FEATURE TYPES
# ==================================================

print("\n[4/10] Identifying feature types...")

num_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

cat_cols = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

print(f"Numerical features: {len(num_cols)}")
print(f"Categorical features: {len(cat_cols)}")


# ==================================================
# 6. PREPROCESSING PIPELINE
# ==================================================

print("\n[5/10] Building preprocessing pipeline...")

num_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])

cat_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])


# ==================================================
# 7. TRAIN / TEST SPLIT
# ==================================================

print("\n[6/10] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# ==================================================
# 8. DEFINE MODELS
# ==================================================

print("\n[7/10] Preparing model candidates...")

candidates = {

    "RandomForest": RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

}


# ==================================================
# 9. CROSS VALIDATION
# ==================================================

print("\nComparing models using cross-validation...")

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_results = {}

best_score = -np.inf
best_name = None
best_model = None

for name, classifier in candidates.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=1,
        error_score="raise"
    )

    mean_score = float(scores.mean())
    std_score = float(scores.std())

    cv_results[name] = {
        "mean_f1": mean_score,
        "std_f1": std_score,
        "fold_scores": scores.tolist()
    }

    print(
        f"{name}: "
        f"F1={mean_score:.4f} "
        f"(+/- {std_score:.4f})"
    )

    if mean_score > best_score:

        best_score = mean_score
        best_name = name
        best_model = pipeline


if best_model is None:
    raise RuntimeError("No model was successfully trained.")

print(f"\nSelected model: {best_name}")


# ==================================================
# 10. TRAIN FINAL MODEL
# ==================================================

print("\n[8/10] Training selected model...")

best_model.fit(X_train, y_train)


# ==================================================
# 11. PREDICTIONS
# ==================================================

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(X_test)[
    :,
    positive_class
]


# ==================================================
# 12. EVALUATION METRICS
# ==================================================

print("\n[9/10] Evaluating model...")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=positive_class,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=label_encoder.classes_.tolist(),
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)


# ==================================================
# 13. CONFUSION MATRIX GRAPH
# ==================================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    linewidths=0.5
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig(CM_PATH, dpi=300)
plt.close()


# ==================================================
# 14. ROC CURVE
# ==================================================

fig, ax = plt.subplots(figsize=(8, 6))

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    ax=ax,
    name=best_name
)

ax.set_title("ROC Curve")
fig.tight_layout()
fig.savefig(ROC_PATH, dpi=300)
plt.close(fig)


# ==================================================
# 15. PRECISION RECALL CURVE
# ==================================================

fig, ax = plt.subplots(figsize=(8, 6))

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_prob,
    ax=ax,
    name=best_name
)

ax.set_title("Precision-Recall Curve")
fig.tight_layout()
fig.savefig(PR_PATH, dpi=300)
plt.close(fig)


# ==================================================
# 16. SAVE EVALUATION JSON
# ==================================================

results = {

    "model": best_name,

    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "dataset": {
        "total_samples": int(len(df)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "numerical_features": num_cols,
        "categorical_features": cat_cols
    },

    "cross_validation": cv_results,

    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc)
    },

    "classification_report": report,

    "confusion_matrix": cm.tolist(),

    "target_classes": label_encoder.classes_.tolist(),

    "positive_class": POSITIVE_LABEL,

    "configuration": {
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE
    }

}

with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 17. SAVE MODEL
# ==================================================

print("\n[10/10] Saving model artifacts...")

joblib.dump(
    best_model,
    MODEL_PATH
)

joblib.dump(
    label_encoder,
    ENCODER_PATH
)


# ==================================================
# 18. SAVE MODEL METADATA
# ==================================================

metadata = {

    "model_name": best_name,

    "target_column": TARGET,

    "target_classes": label_encoder.classes_.tolist(),

    "positive_class": POSITIVE_LABEL,

    "numerical_columns": num_cols,

    "categorical_columns": cat_cols,

    "input_columns": X.columns.tolist(),

    "feature_count": len(X.columns)

}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ==================================================
# 19. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 50)
print("             TRAINING COMPLETE")
print("=" * 50)

print(f"Model:       {best_name}")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"F1-score:    {f1:.4f}")
print(f"ROC-AUC:     {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

print("\nSaved artifacts:")

for path in [
    MODEL_PATH,
    ENCODER_PATH,
    METADATA_PATH,
    RESULTS_PATH,
    CM_PATH,
    ROC_PATH,
    PR_PATH
]:
    print(f"  {path.relative_to(ROOT)}")

print("\nTraining completed successfully.")
