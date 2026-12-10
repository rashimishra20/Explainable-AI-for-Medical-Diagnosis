"""
xai_engine.py - loads the TRAINED models and produces explanations.

Tabular : models/diabetes_model.pkl + models/scaler.pkl (+ background.csv, metadata.json)
          -> prediction, SHAP (TreeExplainer), LIME
Image   : models/pneumonia_resnet.pt (ResNet-18, 1-logit head) -> prediction + Grad-CAM

If the artefacts are missing the engines fall back to DEMO MODE (synthetic data /
untrained CNN) so the app still starts. Run train_tabular.py / train_image.py first.
Research prototype - not a medical device.
"""
import base64
import json
import threading
from io import BytesIO
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from lime.lime_tabular import LimeTabularExplainer
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

BASE = Path(__file__).parent
MODELS = BASE / "models"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
DEMOGRAPHIC = {"Age", "Pregnancies"}  # used for the simple bias indicator
TAB_CLASSES = ["Low diabetes risk", "High diabetes risk"]


def _png_b64(bgr: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".png", bgr)[1].tobytes()).decode()


def _make_shap(model, bg_scaled):
    """TreeExplainer. XGBoost is explained in probability units (like RandomForest) via an
    interventional explainer with a small background sample."""
    if type(model).__name__.startswith("XGB"):
        return shap.TreeExplainer(model, data=shap.sample(bg_scaled, 100, random_state=0),
                                  feature_perturbation="interventional", model_output="probability")
    return shap.TreeExplainer(model)


# --------------------------------------------------------------------- tabular
class TabularEngine:
    def __init__(self):
        files = [MODELS / n for n in ("diabetes_model.pkl", "scaler.pkl", "background.csv")]
        if all(f.exists() for f in files):
            self.model, self.pre = joblib.load(files[0]), joblib.load(files[1])
            self.background = pd.read_csv(files[2])[FEATURES].values
            meta_p = MODELS / "metadata.json"
            self.meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            self.demo_mode = False
        else:
            print("WARNING: trained tabular artefacts not found - DEMO MODE. Run train_tabular.py")
            self._fit_demo()
            self.demo_mode = True
        self.metrics = self.meta.get("metrics", {})
        # Screening threshold tuned in train_tabular.py (falls back to 0.5 if absent)
        self.threshold = float(self.meta.get("tuned_threshold", {}).get("threshold", 0.5))
        scaler = self.pre.named_steps["scaler"]
        self.shap = _make_shap(self.model, scaler.transform(self.background))
        # LIME works in RAW units so its rules read "Glucose > 140", not scaled thresholds
        self.lime = LimeTabularExplainer(self.background, feature_names=FEATURES,
                                         class_names=TAB_CLASSES, discretize_continuous=True, random_state=42)
        self._lime_predict = lambda z: self.model.predict_proba(scaler.transform(z))

    def _fit_demo(self):
        r = np.random.default_rng(42); n = 1500
        d = pd.DataFrame({"Pregnancies": r.poisson(3.5, n).clip(0, 17), "Glucose": r.normal(120, 32, n).clip(50, 250),
                          "BloodPressure": r.normal(72, 12, n).clip(30, 130), "SkinThickness": r.normal(26, 10, n).clip(0, 80),
                          "Insulin": r.gamma(2.0, 60, n).clip(0, 600), "BMI": r.normal(32, 7, n).clip(15, 65),
                          "DiabetesPedigreeFunction": r.gamma(2.0, 0.25, n).clip(0.05, 2.5),
                          "Age": (r.gamma(5, 6, n) + 21).clip(21, 85)})
        logit = (-10.2 + 0.034 * d.Glucose + 0.075 * d.BMI + 0.025 * d.Age + 0.9 * d.DiabetesPedigreeFunction
                 + 0.05 * d.Pregnancies + 0.008 * d.BloodPressure)
        y = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        Xtr, Xte, ytr, yte = train_test_split(d.values, y, test_size=0.2, stratify=y, random_state=42)
        self.pre = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]).fit(Xtr)
        self.model = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=42
                                            ).fit(self.pre.transform(Xtr), ytr)
        self.background = self.pre.named_steps["imputer"].transform(Xtr)
        self.meta = {"model": "RandomForest (synthetic demo)",
                     "metrics": {"accuracy": float(self.model.score(self.pre.transform(Xte), yte))}}

    def explain(self, rec: dict) -> dict:
        raw = np.array([[rec[f] for f in FEATURES]], dtype=float)
        # Same cleaning as training: a 0 in these columns means "not measured" -> median-impute
        missing = [f for f in ZERO_AS_MISSING if raw[0, FEATURES.index(f)] == 0]
        for f in missing:
            raw[0, FEATURES.index(f)] = np.nan
        x_raw = self.pre.named_steps["imputer"].transform(raw)          # raw units, no NaN
        x = self.pre.named_steps["scaler"].transform(x_raw)             # model input
        proba = self.model.predict_proba(x)[0]
        risk = float(proba[1])
        pred = int(risk >= self.threshold)   # tuned screening threshold instead of a fixed 0.5

        # --- SHAP: contribution of each feature toward the HIGH-risk class (probability units)
        sv = self.shap.shap_values(x, check_additivity=False)
        if isinstance(sv, list):
            sv = np.asarray(sv[1])[0]
        else:
            sv = np.asarray(sv)
            sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        base = float(np.atleast_1d(self.shap.expected_value)[-1])
        shap_out = sorted([{"feature": f, "value": float(x_raw[0, i]), "shap": float(sv[i])}
                           for i, f in enumerate(FEATURES)], key=lambda d: abs(d["shap"]), reverse=True)

        # --- LIME: local surrogate around this patient (raw feature space)
        exp = self.lime.explain_instance(x_raw[0], self._lime_predict, num_features=len(FEATURES),
                                         labels=(1,), num_samples=2000)
        rule_text = [r for r, _ in exp.as_list(label=1)]
        lime_out = [{"rule": rule_text[k], "feature": FEATURES[i], "weight": float(w)}
                    for k, (i, w) in enumerate(exp.as_map()[1])]

        # --- explanation consistency: overlap of SHAP's and LIME's top-3 features
        agreement = len({d["feature"] for d in shap_out[:3]} & {d["feature"] for d in lime_out[:3]}) / 3

        tot = sum(abs(d["shap"]) for d in shap_out) or 1e-9
        demo_share = sum(abs(d["shap"]) for d in shap_out if d["feature"] in DEMOGRAPHIC) / tot
        flags = []
        if missing:
            flags.append(f"Not-measured values ({', '.join(missing)}) were replaced by training-set medians.")
        if demo_share > 0.35:
            flags.append(f"Demographic features (age/pregnancies) drive {demo_share:.0%} of this prediction.")
        if agreement < 0.67:
            flags.append(f"SHAP and LIME agree on only {agreement:.0%} of top-3 features - explanation may be unstable.")
        if abs(risk - self.threshold) < 0.10:
            flags.append("Borderline case: the estimated risk is close to the decision threshold - clinical review strongly advised.")
        if pred == 1 and risk < 0.5:
            flags.append(f"Classified high risk because the screening threshold ({self.threshold:.0%}) is set below 50% to favour sensitivity.")
        if self.demo_mode:
            flags.append("DEMO MODE: model trained on synthetic data. Run train_tabular.py.")

        return {
            "prediction": TAB_CLASSES[pred], "predicted_class": pred,
            "confidence": float(proba[pred] * 100),
            "risk_probability": float(risk * 100), "decision_threshold": float(self.threshold * 100),
            "probabilities": {c: float(p * 100) for c, p in zip(TAB_CLASSES, proba)},
            "shap": {"base_value": base, "features": shap_out},
            "lime": lime_out, "explanation_agreement": agreement,
            "bias_indicators": {"demographic_share": float(demo_share), "flags": flags},
            "clinical_summary": self._summary(pred, risk, self.threshold, shap_out),
            "model_accuracy": float(self.metrics.get("accuracy", 0.0)),
            "model_metrics": self.metrics, "model_name": self.meta.get("model"),
            "demo_mode": self.demo_mode,
        }

    @staticmethod
    def _summary(pred, risk, thr, shap_out) -> str:
        parts = [f"{d['feature']} ({d['value']:.1f}) {'raised' if d['shap'] > 0 else 'lowered'} the estimated risk"
                 for d in shap_out[:3]]
        txt = (f"The model estimates a diabetes risk of {risk*100:.0f}% (screening threshold {thr*100:.0f}%) and "
               f"classifies this patient as '{TAB_CLASSES[pred]}'. "
               f"The most influential factors were: {'; '.join(parts)}. ")
        if abs(risk - thr) < 0.10:
            txt += "The estimate is close to the threshold, so confirmatory testing is recommended. "
        return txt + "This output is decision support only and must be interpreted by a qualified clinician."


# ----------------------------------------------------------------------- image
class ImageEngine:
    CLASSES = ["NORMAL", "PNEUMONIA"]

    def __init__(self):
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(512, 1)  # single logit: sigmoid -> P(pneumonia), matches train_image.py
        w = MODELS / "pneumonia_resnet.pt"
        self.demo_mode = not w.exists()
        if self.demo_mode:
            print("WARNING: models/pneumonia_resnet.pt not found - DEMO MODE. Run train_image.py")
        else:
            m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        self.model = m.eval()
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self._lock = threading.Lock()  # hooks keep state on self -> serialise requests
        self._acts = self._grads = None
        m.layer4[-1].register_forward_hook(self._fwd_hook)  # Grad-CAM target: last conv block

    def _fwd_hook(self, _mod, _inp, out):
        self._acts = out
        out.register_hook(lambda g: setattr(self, "_grads", g))  # tensor hook: safe with in-place ReLU

    def explain(self, data: bytes) -> dict:
        img = Image.open(BytesIO(data)).convert("RGB")
        x = self.tf(img).unsqueeze(0)
        with self._lock:
            self.model.zero_grad()
            logit = self.model(x)[0, 0]
            p = torch.sigmoid(logit).item()
            idx = int(p >= 0.5)
            (logit if idx == 1 else -logit).backward()  # gradient of the PREDICTED class score
            wts = self._grads.mean(dim=(2, 3), keepdim=True)  # Grad-CAM channel weights
            cam = torch.relu((wts * self._acts).sum(1))[0].detach().numpy()
        probs = np.array([1 - p, p])
        cam = cv2.resize((cam - cam.min()) / (cam.max() - cam.min() + 1e-8), (224, 224))

        base_bgr = cv2.cvtColor(np.array(img.resize((224, 224))), cv2.COLOR_RGB2BGR)
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(base_bgr, 0.55, heat, 0.45, 0)

        # Reliability heuristic: attention on the outer border (text markers, image edges)
        # is a common sign of shortcut learning.
        inner = np.zeros_like(cam, bool); inner[34:-34, 34:-34] = True
        edge = float(cam[~inner].sum() / (cam.sum() + 1e-8))
        flags = []
        if edge > 0.40:
            flags.append(f"{edge:.0%} of attention lies on the image border - possible artefact/shortcut.")
        if probs.max() < 0.65:
            flags.append("Low model confidence - radiologist review strongly advised.")
        flags.append("Model was trained on paediatric chest X-rays; performance on other populations/scanners is unvalidated."
                     if not self.demo_mode else "DEMO MODE: untrained network, predictions are NOT meaningful. Run train_image.py.")

        label = self.CLASSES[idx]
        return {
            "prediction": label, "predicted_class": idx, "confidence": float(probs[idx] * 100),
            "probabilities": {c: float(v * 100) for c, v in zip(self.CLASSES, probs)},
            "original_image": _png_b64(base_bgr), "gradcam_image": _png_b64(overlay),
            "bias_indicators": {"edge_attention": edge, "flags": flags},
            "clinical_summary": (
                f"The model predicts '{label}' with {probs[idx]*100:.0f}% confidence. The heatmap highlights "
                "image regions (warm colours) that contributed most to this decision; the clinician should check "
                "that they correspond to anatomically plausible areas (e.g. lung fields). "
                "Decision support only - not a diagnosis."),
            "demo_mode": self.demo_mode,
        }