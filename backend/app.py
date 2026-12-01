# -*- coding: utf-8 -*-
"""
Alzheimer's Disease Classification - Unified FastAPI Backend
Combines:
  1. Triebkorn et al. (2022) Empirical + Simulated Biomarker ML Classifier (HC / MCI / AD)
  2. OASIS Vision Transformer (ViT) MRI Classifier + Grad-CAM + Temperature Scaling
  3. Weighted Multimodal Fusion (MRI ViT + Biomarker SVM)
"""

import base64
import io
import pathlib
import sys
import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from transformers import ViTForImageClassification, ViTImageProcessor

warnings.filterwarnings("ignore")

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_TEMPERATURE, FALLBACK_PROCESSOR_ID, LABELS as MRI_LABELS, MODEL_ID
from gradcam_utils import generate_gradcam, overlay_heatmap

np.random.seed(42)

app = FastAPI(title="Alzheimer's Multimodal Classification API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Biologically Calibrated Weights (sum = 1.0)
# ─────────────────────────────────────────────
# Biomarker composite risk weights (all 5 active modalities)
BIOMARKER_RISK_WEIGHTS = {
    "tau": 0.25,     # Neurofibrillary tangle burden
    "abeta": 0.20,   # Amyloid-beta plaque load
    "pet": 0.15,     # FDG-PET metabolic dysfunction
    "volume": 0.25,  # Structural cortical/hippocampal atrophy
    "freq": 0.15,    # Neural oscillation slowing
}

# Multimodal fusion default weights (MRI ViT + Biomarker SVM)
DEFAULT_FUSION_WEIGHTS = {
    "mri": 0.55,
    "biomarker": 0.45,
}

# Severity weights for 4-class OASIS MRI labels -> normalized risk [0, 1]
MRI_SEVERITY_WEIGHTS = {
    "Non Demented": 0.00,
    "Very mild Dementia": 0.45,
    "Mild Dementia": 0.80,
    "Moderate Dementia": 1.00,
}


# ─────────────────────────────────────────────
#  Realistic Synthetic Data Generator
# ─────────────────────────────────────────────
def generate_synthetic_data(n_subjects: int = 180, random_state: int = 42):
    rng = np.random.RandomState(random_state)
    n_per_class = n_subjects // 3
    n_ad = n_subjects - 2 * n_per_class

    N_REGIONS = 68
    N_VOL = 34

    class_params = {
        "HC": dict(
            tau=0.28, tau_sd=0.18, pet=0.42, pet_sd=0.16,
            abeta=0.45, abeta_sd=0.18, vol=1.00, vol_sd=0.12,
            freq=10.2, freq_sd=1.1, bifurc=0.18, bifurc_sd=0.12,
        ),
        "MCI": dict(
            tau=0.52, tau_sd=0.20, pet=0.60, pet_sd=0.18,
            abeta=0.68, abeta_sd=0.20, vol=0.86, vol_sd=0.13,
            freq=9.1, freq_sd=1.2, bifurc=0.48, bifurc_sd=0.15,
        ),
        "AD": dict(
            tau=0.82, tau_sd=0.22, pet=0.88, pet_sd=0.18,
            abeta=0.90, abeta_sd=0.18, vol=0.68, vol_sd=0.14,
            freq=7.8, freq_sd=1.3, bifurc=0.82, bifurc_sd=0.14,
        ),
    }

    Xdict = {k: [] for k in ["Tau_reg", "PET", "Abeta_reg", "Volumes", "tPET", "Freq_reg", "Bifurcations"]}
    Y_list = []

    for label_idx, (_, p) in enumerate(class_params.items(), start=1):
        n = n_per_class if label_idx < 3 else n_ad
        region_factor = rng.normal(0, 0.12, (n, 1))

        tau = (rng.normal(p["tau"], p["tau_sd"], (n, N_REGIONS)) + region_factor * 0.4).clip(0, 2.5)
        pet = (rng.normal(p["pet"], p["pet_sd"], (n, N_REGIONS)) + region_factor * 0.3).clip(0, 2.5)
        abeta = (rng.normal(p["abeta"], p["abeta_sd"], (n, N_REGIONS)) + region_factor * 0.35).clip(0, 2.5)
        vols = (rng.normal(p["vol"], p["vol_sd"], (n, N_VOL)) - region_factor * 0.2).clip(0.2, 1.8)
        tpet = rng.normal(p["pet"], p["pet_sd"] * 1.2, (n, 1)).clip(0, 2.5)
        freq = (rng.normal(p["freq"], p["freq_sd"], (n, N_REGIONS)) + region_factor * (-0.5)).clip(4, 16)
        bifurc = rng.normal(p["bifurc"], p["bifurc_sd"], (n, 1)).clip(0, 1)

        n_outliers = max(1, int(n * 0.05))
        outlier_idx = rng.choice(n, n_outliers, replace=False)
        tau[outlier_idx] += rng.normal(0, 0.35, (n_outliers, N_REGIONS))
        pet[outlier_idx] += rng.normal(0, 0.30, (n_outliers, N_REGIONS))
        abeta[outlier_idx] += rng.normal(0, 0.30, (n_outliers, N_REGIONS))

        Xdict["Tau_reg"].append(tau)
        Xdict["PET"].append(pet)
        Xdict["Abeta_reg"].append(abeta)
        Xdict["Volumes"].append(vols)
        Xdict["tPET"].append(tpet)
        Xdict["Freq_reg"].append(freq)
        Xdict["Bifurcations"].append(bifurc)
        Y_list.extend([label_idx] * n)

    for k in Xdict:
        Xdict[k] = np.vstack(Xdict[k])

    return Xdict, np.array(Y_list)


def compute_biomarker_risk(tau: float, pet: float, abeta: float, volume: float, freq: float) -> float:
    """Compute weighted composite risk score in [0, 1] using BIOMARKER_RISK_WEIGHTS."""
    w = BIOMARKER_RISK_WEIGHTS
    raw = (
        w["tau"] * np.clip(tau / 2.5, 0.0, 1.0)
        + w["abeta"] * np.clip(abeta / 2.5, 0.0, 1.0)
        + w["pet"] * np.clip(pet / 2.5, 0.0, 1.0)
        + w["volume"] * np.clip(1.0 - volume / 1.8, 0.0, 1.0)
        + w["freq"] * np.clip(1.0 - freq / 16.0, 0.0, 1.0)
    )
    return float(np.clip(raw, 0.0, 1.0))


def build_feature_matrix(Xdict, varnames):
    X = np.concatenate([Xdict[k] for k in varnames], axis=1)
    std = np.std(X, axis=0)
    return X[:, std > 0]


def make_flat_dataframe(Xdict, Y):
    CLASS_NAMES = ["HC", "MCI", "AD"]
    rows = []
    for i in range(Y.shape[0]):
        tau_m = float(np.mean(Xdict["Tau_reg"][i]))
        pet_m = float(np.mean(Xdict["PET"][i]))
        abeta_m = float(np.mean(Xdict["Abeta_reg"][i]))
        vol_m = float(np.mean(Xdict["Volumes"][i]))
        freq_m = float(np.mean(Xdict["Freq_reg"][i]))
        rows.append({
            "subject_id": i + 1,
            "class_label": CLASS_NAMES[int(Y[i]) - 1],
            "class_code": int(Y[i]),
            "tau_mean": round(tau_m, 4),
            "tau_std": round(float(np.std(Xdict["Tau_reg"][i])), 4),
            "pet_mean": round(pet_m, 4),
            "pet_std": round(float(np.std(Xdict["PET"][i])), 4),
            "abeta_mean": round(abeta_m, 4),
            "abeta_std": round(float(np.std(Xdict["Abeta_reg"][i])), 4),
            "volume_mean": round(vol_m, 4),
            "volume_std": round(float(np.std(Xdict["Volumes"][i])), 4),
            "tpet": round(float(Xdict["tPET"][i][0]), 4),
            "freq_mean": round(freq_m, 4),
            "freq_std": round(float(np.std(Xdict["Freq_reg"][i])), 4),
            "bifurcation": round(float(Xdict["Bifurcations"][i][0]), 4),
            "risk_score": round(compute_biomarker_risk(tau_m, pet_m, abeta_m, vol_m, freq_m), 4),
        })
    return pd.DataFrame(rows)


# ─── Startup Initialization ─────────────────────
print("Generating realistic synthetic dataset ...")
XDICT, Y = generate_synthetic_data(n_subjects=180)
EMP_VARS = ["Tau_reg", "PET", "Abeta_reg", "Volumes", "tPET"]
SIM_VARS = ["Freq_reg", "Bifurcations"]
ALL_VARS = EMP_VARS + SIM_VARS
CLASS_NAMES = ["HC", "MCI", "AD"]

FLAT_DF = make_flat_dataframe(XDICT, Y)
CSV_PATH = pathlib.Path(__file__).parent / "synthetic_alzheimers_dataset.csv"
FLAT_DF.to_csv(CSV_PATH, index=False)

# Pre-fit the 5-feature biomarker SVM pipeline once on startup
_X_BIOMARKER = np.column_stack([
    np.mean(XDICT["Tau_reg"], axis=1),
    np.mean(XDICT["PET"], axis=1),
    np.mean(XDICT["Abeta_reg"], axis=1),
    np.mean(XDICT["Volumes"], axis=1),
    np.mean(XDICT["Freq_reg"], axis=1),
])
BIOMARKER_PIPE = Pipeline([
    ("scaler", RobustScaler()),
    ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)),
])
BIOMARKER_PIPE.fit(_X_BIOMARKER, Y)

# Lazy-loaded cache for HuggingFace ViT MRI model
_MRI_MODEL_CACHE = {}


def get_mri_model():
    """Load and cache the ViT MRI model and processor on first use."""
    if _MRI_MODEL_CACHE:
        return (
            _MRI_MODEL_CACHE["model"],
            _MRI_MODEL_CACHE["processor"],
            _MRI_MODEL_CACHE["device"],
            _MRI_MODEL_CACHE["processor_source"],
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()

    try:
        processor = ViTImageProcessor.from_pretrained(MODEL_ID)
        processor_source = MODEL_ID
    except Exception:
        processor = ViTImageProcessor.from_pretrained(FALLBACK_PROCESSOR_ID)
        processor_source = FALLBACK_PROCESSOR_ID

    print(f"[INFO] MRI ViT loaded on {device} | Using processor from: {processor_source}")
    _MRI_MODEL_CACHE.update({
        "model": model,
        "processor": processor,
        "device": device,
        "processor_source": processor_source,
    })
    return model, processor, device, processor_source


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _map_mri_to_stages(mri_probs: Dict[str, float]) -> Dict[str, float]:
    """Map 4 OASIS MRI classes to 3 clinical stages (HC, MCI, AD)."""
    hc = float(mri_probs.get("Non Demented", 0.0))
    mci = float(mri_probs.get("Very mild Dementia", 0.0))
    ad = float(mri_probs.get("Mild Dementia", 0.0) + mri_probs.get("Moderate Dementia", 0.0))
    total = hc + mci + ad or 1.0
    return {
        "HC": round(hc / total, 4),
        "MCI": round(mci / total, 4),
        "AD": round(ad / total, 4),
    }


def _run_mri_inference(image: Image.Image, temperature: float, confidence_threshold: float) -> dict:
    model, processor, device, processor_source = get_mri_model()
    rgb_image = image.convert("RGB") if image.mode != "RGB" else image

    inputs = processor(images=rgb_image, return_tensors="pt")
    input_tensor = inputs["pixel_values"].to(device)

    with torch.no_grad():
        logits = model(input_tensor).logits
        scaled_logits = logits / max(temperature, 1e-4)
        probs_tensor = F.softmax(scaled_logits, dim=-1)[0]
        probs_np = probs_tensor.cpu().numpy()
        pred_idx = int(np.argmax(probs_np))

    heatmap = generate_gradcam(model, processor, rgb_image, pred_idx, device)
    overlay_rgb, gray_resized = overlay_heatmap(rgb_image, heatmap, alpha=0.4, img_size=224)

    probabilities = {MRI_LABELS[i]: round(float(probs_np[i]), 4) for i in range(len(MRI_LABELS))}
    stage_probabilities = _map_mri_to_stages(probabilities)
    predicted_stage = max(stage_probabilities, key=stage_probabilities.get)
    confidence = float(probs_np[pred_idx])
    mri_risk = sum(probabilities[lbl] * MRI_SEVERITY_WEIGHTS[lbl] for lbl in MRI_LABELS)

    return {
        "predicted_class": MRI_LABELS[pred_idx],
        "predicted_class_id": pred_idx,
        "predicted_stage": predicted_stage,
        "confidence": round(confidence, 4),
        "low_confidence": confidence < confidence_threshold,
        "confidence_threshold": confidence_threshold,
        "temperature": temperature,
        "probabilities": probabilities,
        "stage_probabilities": stage_probabilities,
        "mri_risk_score": round(float(mri_risk), 4),
        "original_image": _pil_to_base64_png(gray_resized.convert("RGB")),
        "heatmap_overlay": _pil_to_base64_png(Image.fromarray(overlay_rgb)),
        "processor_source": processor_source,
        "device": device.type.upper(),
        "model_id": MODEL_ID,
    }


def _run_biomarker_inference(tau: float, pet: float, abeta: float, volume: float, freq: float) -> dict:
    x_new = np.array([[tau, pet, abeta, volume, freq]])
    proba = BIOMARKER_PIPE.predict_proba(x_new)[0]
    pred = int(BIOMARKER_PIPE.predict(x_new)[0])
    risk = compute_biomarker_risk(tau, pet, abeta, volume, freq)
    return {
        "predicted_class": CLASS_NAMES[pred - 1],
        "probabilities": {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(proba)},
        "risk_score": round(risk, 4),
        "risk_weights": BIOMARKER_RISK_WEIGHTS,
    }


# ─────────────────────────────────────────────
#  ML Experiment Helper
# ─────────────────────────────────────────────
def run_classification(varnames, n_splits=10, classifier="svm"):
    X = build_feature_matrix(XDICT, varnames)
    if classifier == "svm":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42, class_weight="balanced")
    else:
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")

    pipe = Pipeline([("scaler", RobustScaler()), ("clf", clf)])
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=88)

    all_y_true, all_y_pred, scores = [], [], []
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
    report = classification_report(all_y_true, all_y_pred, target_names=CLASS_NAMES, labels=[1, 2, 3], output_dict=True)

    fi = None
    if classifier == "rfc":
        pipe.fit(X, Y)
        fi = pipe.named_steps["clf"].feature_importances_.tolist()

    return dict(
        f1_scores=[round(s, 4) for s in scores],
        mean_f1=round(float(np.mean(scores)), 4),
        std_f1=round(float(np.std(scores)), 4),
        accuracy=round(float(accuracy_score(all_y_true, all_y_pred)), 4),
        confusion_matrix=cm.tolist(),
        confusion_matrix_normalized=cm_norm.tolist(),
        report=report,
        feature_importance=fi,
    )


# ─────────────────────────────────────────────
#  Pydantic Models
# ─────────────────────────────────────────────
class ClassifyRequest(BaseModel):
    feature_set: str = "empirical"
    classifier: str = "svm"
    n_splits: int = 10


class PredictRequest(BaseModel):
    tau: float
    pet: float
    abeta: float
    volume: float
    freq: float = 9.5


# ─────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Alzheimer's Multimodal Classification API",
        "status": "running",
        "mri_model": MODEL_ID,
        "biomarker_risk_weights": BIOMARKER_RISK_WEIGHTS,
        "default_fusion_weights": DEFAULT_FUSION_WEIGHTS,
    }


@app.get("/dataset/info")
def dataset_info():
    unique, counts = np.unique(Y, return_counts=True)
    dist = {CLASS_NAMES[int(u) - 1]: int(c) for u, c in zip(unique, counts)}
    X_emp = build_feature_matrix(XDICT, EMP_VARS)
    X_sim = build_feature_matrix(XDICT, SIM_VARS)
    return {
        "n_subjects": int(Y.shape[0]),
        "n_classes": 3,
        "class_names": CLASS_NAMES,
        "class_distribution": dist,
        "empirical_features": EMP_VARS,
        "simulated_features": SIM_VARS,
        "n_empirical_features": int(X_emp.shape[1]),
        "n_simulated_features": int(X_sim.shape[1]),
        "n_combined_features": int(X_emp.shape[1] + X_sim.shape[1]),
        "dataset_type": "Realistic synthetic (with class overlap)",
        "csv_available": True,
        "biomarker_risk_weights": BIOMARKER_RISK_WEIGHTS,
        "default_fusion_weights": DEFAULT_FUSION_WEIGHTS,
        "default_temperature": DEFAULT_TEMPERATURE,
    }


@app.get("/dataset/samples")
def dataset_samples(n: int = 20):
    return {"samples": FLAT_DF.head(n).to_dict(orient="records")}


@app.get("/dataset/distributions")
def feature_distributions():
    result = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES, start=1):
        mask = Y == cls_idx
        result[cls_name] = {
            "tau": round(float(np.mean(XDICT["Tau_reg"][mask])), 3),
            "pet": round(float(np.mean(XDICT["PET"][mask])), 3),
            "abeta": round(float(np.mean(XDICT["Abeta_reg"][mask])), 3),
            "volume": round(float(np.mean(XDICT["Volumes"][mask])), 3),
            "freq": round(float(np.mean(XDICT["Freq_reg"][mask])), 3),
            "bifurc": round(float(np.mean(XDICT["Bifurcations"][mask])), 3),
        }
    return result


@app.get("/dataset/download")
def download_csv():
    buf = io.StringIO()
    FLAT_DF.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=synthetic_alzheimers_dataset.csv"},
    )


@app.get("/dataset/stats")
def dataset_stats():
    stats = {}
    for cls in CLASS_NAMES:
        sub = FLAT_DF[FLAT_DF["class_label"] == cls]
        stats[cls] = {
            col: {"mean": round(sub[col].mean(), 4), "std": round(sub[col].std(), 4)}
            for col in ["tau_mean", "pet_mean", "abeta_mean", "volume_mean", "freq_mean", "bifurcation", "risk_score"]
        }
    return stats


@app.post("/classify")
def classify(req: ClassifyRequest):
    if req.feature_set == "empirical":
        varnames = EMP_VARS
    elif req.feature_set == "simulated":
        varnames = SIM_VARS
    elif req.feature_set == "combined":
        varnames = ALL_VARS
    else:
        raise HTTPException(400, "Invalid feature_set")
    if req.classifier not in ("svm", "rfc"):
        raise HTTPException(400, "Invalid classifier")
    if not (1 <= req.n_splits <= 50):
        raise HTTPException(400, "n_splits must be 1-50")

    result = run_classification(varnames, req.n_splits, req.classifier)
    result["feature_set"] = req.feature_set
    result["classifier"] = req.classifier
    return result


@app.post("/classify/compare")
def classify_compare(classifier: str = "svm", n_splits: int = 10):
    if classifier not in ("svm", "rfc"):
        raise HTTPException(400, "Invalid classifier")
    results = {}
    for fset, varnames in [("empirical", EMP_VARS), ("simulated", SIM_VARS), ("combined", ALL_VARS)]:
        r = run_classification(varnames, n_splits, classifier)
        results[fset] = {k: r[k] for k in ("mean_f1", "std_f1", "accuracy", "f1_scores")}
    return results


@app.post("/predict")
def predict_single(req: PredictRequest):
    return _run_biomarker_inference(req.tau, req.pet, req.abeta, req.volume, req.freq)


@app.post("/mri/predict")
async def predict_mri(
    file: UploadFile = File(...),
    temperature: float = Form(DEFAULT_TEMPERATURE),
    confidence_threshold: float = Form(0.6),
):
    if not (0.1 <= temperature <= 5.0):
        raise HTTPException(400, "temperature must be between 0.1 and 5.0")
    if not (0.0 <= confidence_threshold <= 1.0):
        raise HTTPException(400, "confidence_threshold must be between 0.0 and 1.0")

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Invalid image file: {exc}")

    return _run_mri_inference(image, temperature, confidence_threshold)


@app.post("/predict/multimodal")
async def predict_multimodal(
    file: UploadFile = File(...),
    tau: float = Form(0.5),
    pet: float = Form(0.55),
    abeta: float = Form(0.60),
    volume: float = Form(0.90),
    freq: float = Form(9.5),
    temperature: float = Form(DEFAULT_TEMPERATURE),
    confidence_threshold: float = Form(0.6),
    mri_weight: float = Form(DEFAULT_FUSION_WEIGHTS["mri"]),
    biomarker_weight: float = Form(DEFAULT_FUSION_WEIGHTS["biomarker"]),
):
    if mri_weight < 0 or biomarker_weight < 0 or (mri_weight + biomarker_weight) <= 0:
        raise HTTPException(400, "Fusion weights must be non-negative and sum to > 0")
    if not (0.1 <= temperature <= 5.0):
        raise HTTPException(400, "temperature must be between 0.1 and 5.0")

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Invalid image file: {exc}")

    total_w = mri_weight + biomarker_weight
    w_mri = float(mri_weight / total_w)
    w_bio = float(biomarker_weight / total_w)

    mri_res = _run_mri_inference(image, temperature, confidence_threshold)
    bio_res = _run_biomarker_inference(tau, pet, abeta, volume, freq)

    fused_probs = {}
    for stage in CLASS_NAMES:
        fused_probs[stage] = round(
            w_mri * mri_res["stage_probabilities"][stage] + w_bio * bio_res["probabilities"][stage],
            4,
        )

    # Renormalize to sum strictly to 1.0 after rounding
    s_tot = sum(fused_probs.values()) or 1.0
    fused_probs = {k: round(v / s_tot, 4) for k, v in fused_probs.items()}

    predicted_stage = max(fused_probs, key=fused_probs.get)
    fused_conf = float(fused_probs[predicted_stage])
    combined_risk = round(w_mri * mri_res["mri_risk_score"] + w_bio * bio_res["risk_score"], 4)

    return {
        "predicted_stage": predicted_stage,
        "confidence": round(fused_conf, 4),
        "low_confidence": fused_conf < confidence_threshold,
        "confidence_threshold": confidence_threshold,
        "stage_probabilities": fused_probs,
        "combined_risk_score": combined_risk,
        "weights_used": {"mri": round(w_mri, 4), "biomarker": round(w_bio, 4)},
        "mri_result": mri_res,
        "biomarker_result": bio_res,
    }
