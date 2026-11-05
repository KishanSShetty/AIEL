# -*- coding: utf-8 -*-
"""
Alzheimer's Disease Classification - FastAPI Backend
Uses synthetic data modeled on the original paper's feature structure.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score, accuracy_score
)
from sklearn.feature_selection import SelectKBest, f_classif
from scipy.stats import shapiro, wilcoxon
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

app = FastAPI(title="Alzheimer's Disease Classification API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Synthetic Data Generator
# ─────────────────────────────────────────────
def generate_synthetic_data(n_subjects: int = 150, random_state: int = 42):
    """
    Generate synthetic Alzheimer's data with:
    - Empirical features: Tau, PET, Amyloid-beta, Brain Volumes
    - Simulated features: Bifurcation parameters, Frequencies
    Classes: 1=HC (Healthy Control), 2=MCI, 3=AD
    """
    rng = np.random.RandomState(random_state)
    n_per_class = n_subjects // 3
    
    class_means = {
        'HC':  {'tau': 0.3, 'pet': 0.4, 'abeta': 0.5, 'volume': 1.0,  'freq': 10.0, 'bifurc': 0.2},
        'MCI': {'tau': 0.6, 'pet': 0.6, 'abeta': 0.7, 'volume': 0.85, 'freq': 9.0,  'bifurc': 0.5},
        'AD':  {'tau': 1.0, 'pet': 1.0, 'abeta': 1.0, 'volume': 0.65, 'freq': 7.5,  'bifurc': 0.9},
    }

    n_regions = 68  # brain atlas regions
    n_vol      = 34
    
    Xdict = {}
    Y_list = []

    for label_idx, (cls, means) in enumerate(class_means.items(), start=1):
        n = n_per_class if label_idx < 3 else n_subjects - 2 * n_per_class

        # Empirical features
        tau   = rng.normal(means['tau'],  0.15, (n, n_regions)).clip(0, 2)
        pet   = rng.normal(means['pet'],  0.15, (n, n_regions)).clip(0, 2)
        abeta = rng.normal(means['abeta'], 0.15, (n, n_regions)).clip(0, 2)
        vols  = rng.normal(means['volume'], 0.1, (n, n_vol)).clip(0.3, 1.5)
        tpet  = rng.normal(means['pet'],  0.2, (n, 1)).clip(0, 2)

        # Simulated features
        freq  = rng.normal(means['freq'],  0.5, (n, n_regions)).clip(5, 15)
        bifurc = rng.normal(means['bifurc'], 0.1, (n, 1)).clip(0, 1)

        for key, val in [('Tau_reg', tau), ('PET', pet), ('Abeta_reg', abeta),
                         ('Volumes', vols), ('tPET', tpet),
                         ('Freq_reg', freq), ('Bifurcations', bifurc)]:
            if key not in Xdict:
                Xdict[key] = val
            else:
                Xdict[key] = np.vstack([Xdict[key], val])

        Y_list.extend([label_idx] * n)

    Y = np.array(Y_list)
    return Xdict, Y


def build_feature_matrix(Xdict, varnames):
    X = np.concatenate([Xdict[k] for k in varnames], axis=1)
    # Remove zero-variance columns
    std = np.std(X, axis=0)
    X = X[:, std > 0]
    return X


# Pre-generate data at startup
print("Generating synthetic dataset …")
XDICT, Y = generate_synthetic_data(n_subjects=150)
EMP_VARS = ['Tau_reg', 'PET', 'Abeta_reg', 'Volumes', 'tPET']
SIM_VARS = ['Freq_reg', 'Bifurcations']
ALL_VARS = EMP_VARS + SIM_VARS
CLASS_NAMES = ['HC', 'MCI', 'AD']
print(f"Dataset ready: {Y.shape[0]} subjects, classes={np.unique(Y)}")


# ─────────────────────────────────────────────
#  ML helpers
# ─────────────────────────────────────────────
def run_classification(varnames: List[str], n_splits: int = 10,
                       classifier: str = "svm"):
    X = build_feature_matrix(XDICT, varnames)

    if classifier == "svm":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42,
                  class_weight="balanced")
    else:
        clf = RandomForestClassifier(n_estimators=100, random_state=42,
                                     class_weight="balanced")

    pipe = Pipeline([("scaler", RobustScaler()), ("clf", clf)])

    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=88)

    all_y_true, all_y_pred = [], []
    scores = []

    for train, test in cv.split(X, Y):
        pipe.fit(X[train], Y[train])
        pred = pipe.predict(X[test])
        all_y_true.extend(Y[test].tolist())
        all_y_pred.extend(pred.tolist())
        scores.append(f1_score(Y[test], pred, average="weighted"))

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    cm = confusion_matrix(all_y_true, all_y_pred, labels=[1, 2, 3])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    report = classification_report(
        all_y_true, all_y_pred, target_names=CLASS_NAMES,
        labels=[1, 2, 3], output_dict=True
    )

    # Feature importances (only for RFC)
    feature_importance = None
    if classifier == "rfc":
        pipe.fit(X, Y)
        feature_importance = pipe.named_steps["clf"].feature_importances_.tolist()

    return {
        "f1_scores": [round(s, 4) for s in scores],
        "mean_f1": round(float(np.mean(scores)), 4),
        "std_f1": round(float(np.std(scores)), 4),
        "accuracy": round(float(accuracy_score(all_y_true, all_y_pred)), 4),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "report": report,
        "feature_importance": feature_importance,
    }


# ─────────────────────────────────────────────
#  Pydantic Models
# ─────────────────────────────────────────────
class ClassifyRequest(BaseModel):
    feature_set: str = "empirical"   # "empirical" | "simulated" | "combined"
    classifier: str = "svm"           # "svm" | "rfc"
    n_splits: int = 10


class PredictRequest(BaseModel):
    tau: float
    pet: float
    abeta: float
    volume: float
    freq: float = 9.5


# ─────────────────────────────────────────────
#  API Endpoints
# ─────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Alzheimer's Disease Classification API", "status": "running"}


@app.get("/dataset/info")
def dataset_info():
    """Return dataset overview."""
    unique, counts = np.unique(Y, return_counts=True)
    class_distribution = {CLASS_NAMES[int(u)-1]: int(c) for u, c in zip(unique, counts)}
    
    # Basic stats for each feature set
    X_emp = build_feature_matrix(XDICT, EMP_VARS)
    X_sim = build_feature_matrix(XDICT, SIM_VARS)
    
    return {
        "n_subjects": int(Y.shape[0]),
        "n_classes": 3,
        "class_names": CLASS_NAMES,
        "class_distribution": class_distribution,
        "empirical_features": EMP_VARS,
        "simulated_features": SIM_VARS,
        "n_empirical_features": int(X_emp.shape[1]),
        "n_simulated_features": int(X_sim.shape[1]),
        "n_combined_features": int(X_emp.shape[1] + X_sim.shape[1]),
    }


@app.get("/dataset/samples")
def dataset_samples(n: int = 20):
    """Return a preview of the dataset (first n rows)."""
    rows = []
    for i in range(min(n, Y.shape[0])):
        rows.append({
            "subject_id": i + 1,
            "class": CLASS_NAMES[int(Y[i]) - 1],
            "tau_mean": round(float(np.mean(XDICT['Tau_reg'][i])), 3),
            "pet_mean": round(float(np.mean(XDICT['PET'][i])), 3),
            "abeta_mean": round(float(np.mean(XDICT['Abeta_reg'][i])), 3),
            "volume_mean": round(float(np.mean(XDICT['Volumes'][i])), 3),
            "freq_mean": round(float(np.mean(XDICT['Freq_reg'][i])), 3),
            "bifurc": round(float(XDICT['Bifurcations'][i][0]), 3),
        })
    return {"samples": rows}


@app.get("/dataset/distributions")
def feature_distributions():
    """Return per-class feature distributions for plotting."""
    result = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES, start=1):
        mask = Y == cls_idx
        result[cls_name] = {
            "tau":    round(float(np.mean(XDICT['Tau_reg'][mask])), 3),
            "pet":    round(float(np.mean(XDICT['PET'][mask])), 3),
            "abeta":  round(float(np.mean(XDICT['Abeta_reg'][mask])), 3),
            "volume": round(float(np.mean(XDICT['Volumes'][mask])), 3),
            "freq":   round(float(np.mean(XDICT['Freq_reg'][mask])), 3),
            "bifurc": round(float(np.mean(XDICT['Bifurcations'][mask])), 3),
        }
    return result


@app.post("/classify")
def classify(req: ClassifyRequest):
    """Run classification experiment with selected feature set & classifier."""
    if req.feature_set == "empirical":
        varnames = EMP_VARS
    elif req.feature_set == "simulated":
        varnames = SIM_VARS
    elif req.feature_set == "combined":
        varnames = ALL_VARS
    else:
        raise HTTPException(status_code=400, detail="Invalid feature_set")

    if req.classifier not in ("svm", "rfc"):
        raise HTTPException(status_code=400, detail="Invalid classifier")

    if not (1 <= req.n_splits <= 50):
        raise HTTPException(status_code=400, detail="n_splits must be 1-50")

    result = run_classification(varnames, n_splits=req.n_splits,
                                classifier=req.classifier)
    result["feature_set"] = req.feature_set
    result["classifier"] = req.classifier
    return result


@app.post("/classify/compare")
def classify_compare(classifier: str = "svm", n_splits: int = 10):
    """Run all three feature sets and return comparison."""
    if classifier not in ("svm", "rfc"):
        raise HTTPException(status_code=400, detail="Invalid classifier")

    results = {}
    for fset, varnames in [("empirical", EMP_VARS),
                            ("simulated", SIM_VARS),
                            ("combined",  ALL_VARS)]:
        r = run_classification(varnames, n_splits=n_splits, classifier=classifier)
        results[fset] = {
            "mean_f1": r["mean_f1"],
            "std_f1":  r["std_f1"],
            "accuracy": r["accuracy"],
            "f1_scores": r["f1_scores"],
        }
    return results


@app.post("/predict")
def predict_single(req: PredictRequest):
    """Predict class for a single patient (simplified 6-feature model)."""
    # Build a simplified model for single-patient prediction
    # Use mean of all regions as single-value features
    X_simple = np.column_stack([
        np.mean(XDICT['Tau_reg'],    axis=1),
        np.mean(XDICT['PET'],        axis=1),
        np.mean(XDICT['Abeta_reg'],  axis=1),
        np.mean(XDICT['Volumes'],    axis=1),
        np.mean(XDICT['Freq_reg'],   axis=1),
        XDICT['Bifurcations'].flatten(),
    ])

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                    probability=True, class_weight="balanced", random_state=42))
    ])
    pipe.fit(X_simple, Y)

    x_new = np.array([[req.tau, req.pet, req.abeta, req.volume, req.freq,
                        0.5]])  # bifurc default
    proba = pipe.predict_proba(x_new)[0]
    pred_class = pipe.predict(x_new)[0]

    return {
        "predicted_class": CLASS_NAMES[int(pred_class) - 1],
        "probabilities": {
            CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(proba)
        },
    }

