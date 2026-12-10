
"""
train_tabular.py - train + evaluate the diabetes model, save artefacts for the API.
 
Run (from backend/):   python train_tabular.py
Options:               --csv path/to/pima.csv   (skip download)   --n_iter 30
                       --no_balance   drop class_weight / scale_pos_weight so predicted probabilities
                                      (the "confidence" shown in the UI) are better calibrated;
                                      the threshold is tuned afterwards instead.
                       --n_boot 1000  bootstrap resamples for the test-set confidence intervals
 
Outputs in backend/models/ (same files/format as before, so the API keeps working):
  diabetes_model.pkl      tuned classifier (XGBoost or RandomForest, whichever wins CV ROC-AUC)
  scaler.pkl              preprocessing Pipeline: median SimpleImputer -> StandardScaler
  background.csv          imputed raw training rows (used to rebuild SHAP/LIME explainers at API start-up)
  metadata.json           feature order, chosen model, best params, test metrics (+ new: CIs, repeated CV,
                          LogisticRegression baseline, validation-tuned threshold, Brier score)
  shap_global_importance.csv / .png   baseline global SHAP importance
 
Additions vs the previous version:
  * LogisticRegression reference baseline (reported only; shows whether the complex model earns its keep)
  * Bootstrap 95% CIs on test accuracy / ROC-AUC  (a single 154-row split is noisy)
  * Repeated stratified 5x5 CV of the winning pipeline on all data (stable estimate for the write-up)
  * Decision threshold tuned on out-of-fold TRAIN predictions (Youden's J), test reported at 0.5 and tuned
  * Brier score of the probabilities, and the --no_balance option
"""
import argparse
import json
import warnings
from pathlib import Path
 
import joblib
import matplotlib
import numpy as np
import pandas as pd
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
 
try:
    from xgboost import XGBClassifier
except ImportError:  # xgboost is optional; RandomForest is used alone if missing
    XGBClassifier = None
 
warnings.filterwarnings("ignore")
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# In the Pima data a 0 in these columns means "not measured", not a real value
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
OUT = Path(__file__).parent / "models"
 
 
def load_data(csv: str | None) -> pd.DataFrame:
    if csv:  # accepts the headerless UCI/jbrownlee file or a Kaggle file with an "Outcome" header
        first = open(csv).readline()
        return pd.read_csv(csv) if "Outcome" in first else pd.read_csv(csv, names=FEATURES + ["Outcome"])
    try:
        return pd.read_csv(URL, names=FEATURES + ["Outcome"])
    except Exception as e:
        print(f"Direct download failed ({e}); trying OpenML...")
        from sklearn.datasets import fetch_openml
        d = fetch_openml("diabetes", version=1, as_frame=True).frame
        d.columns = FEATURES + ["Outcome"]
        d["Outcome"] = (d["Outcome"] == "tested_positive").astype(int)
        return d
 
 
def shap_matrix(explainer, X):
    """Return (n_samples, n_features) SHAP values for the positive class, any shap version."""
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv
 
 
def at_threshold(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": float(thr), "accuracy": float(accuracy_score(y, pred)),
            "recall": float(recall_score(y, pred)), "specificity": float(tn / (tn + fp)),
            "precision": float(precision_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred)),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--n_iter", type=int, default=30, help="random-search candidates per model")
    ap.add_argument("--no_balance", action="store_true",
                    help="no class_weight/scale_pos_weight -> better calibrated probabilities")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for test CIs")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
 
    df = load_data(a.csv)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    print(f"Loaded {len(df)} rows | positives: {df.Outcome.mean():.1%} | missing:\n{df[FEATURES].isna().sum()[lambda s: s > 0]}\n")
    X, y = df[FEATURES], df["Outcome"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
 
    # --- candidate models + search spaces. Preprocessing sits INSIDE the CV pipeline
    # so imputer/scaler are re-fit per fold (no leakage from validation folds).
    pre = lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cands = {"RandomForest": (RandomForestClassifier(random_state=42, n_jobs=-1), {
        "clf__n_estimators": [200, 300, 500], "clf__max_depth": [None, 4, 6, 8, 12],
        "clf__min_samples_leaf": [1, 2, 3, 5], "clf__max_features": ["sqrt", "log2", 0.5],
        "clf__class_weight": [None] if a.no_balance else [None, "balanced"]})}
    if XGBClassifier:
        spw = 1.0 if a.no_balance else float((ytr == 0).sum() / (ytr == 1).sum())
        cands["XGBoost"] = (XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1,
                                          scale_pos_weight=spw), {
            "clf__n_estimators": [100, 200, 300, 500], "clf__max_depth": [2, 3, 4, 5],
            "clf__learning_rate": [0.01, 0.03, 0.05, 0.1], "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0], "clf__min_child_weight": [1, 3, 5],
            "clf__reg_lambda": [1, 3, 10]})
    else:
        print("xgboost not installed -> RandomForest only (pip install xgboost to compare)\n")
 
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best = None, None
    for name, (clf, grid) in cands.items():
        s = RandomizedSearchCV(Pipeline([("pre", pre()), ("clf", clf)]), grid, n_iter=a.n_iter,
                               scoring="roc_auc", cv=cv, random_state=42, n_jobs=-1, refit=True)
        s.fit(Xtr, ytr)
        print(f"{name}: CV ROC-AUC = {s.best_score_:.4f}")
        if best is None or s.best_score_ > best.best_score_:
            best_name, best = name, s
    print(f"\nWinner: {best_name}  params={ {k[5:]: v for k, v in best.best_params_.items()} }\n")
 
    preproc, model = best.best_estimator_.named_steps["pre"], best.best_estimator_.named_steps["clf"]
 
    # --- reference baseline: plain logistic regression through the same preprocessing
    lr = Pipeline([("pre", pre()), ("clf", LogisticRegression(max_iter=2000))])
    lr_cv_auc = float(cross_val_score(lr, Xtr, ytr, scoring="roc_auc", cv=cv).mean())
    lr.fit(Xtr, ytr)
    lr_p = lr.predict_proba(Xte)[:, 1]
    lr_test = {"accuracy": float(accuracy_score(yte, lr_p >= .5)), "roc_auc": float(roc_auc_score(yte, lr_p))}
    print(f"Baseline LogisticRegression: CV ROC-AUC={lr_cv_auc:.4f} | test acc={lr_test['accuracy']:.3f} "
          f"auc={lr_test['roc_auc']:.3f}   (reference only, not deployed)\n")
 
    # --- honest evaluation on the untouched 20% test split
    Xte_s = preproc.transform(Xte)
    proba = model.predict_proba(Xte_s)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
               "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
               "roc_auc": roc_auc_score(yte, proba), "cv_roc_auc": best.best_score_}
    metrics = {k: float(v) for k, v in metrics.items()}
    print(classification_report(yte, pred, target_names=["No diabetes", "Diabetes"]))
    print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(yte, pred))
    print("\n" + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
 
    # bootstrap confidence intervals: how much of the test number is just sampling noise?
    rng, yv = np.random.default_rng(0), yte.values
    accs, aucs = [], []
    for _ in range(a.n_boot):
        i = rng.integers(0, len(yv), len(yv))
        if len(set(yv[i])) < 2:
            continue
        accs.append(accuracy_score(yv[i], pred[i])); aucs.append(roc_auc_score(yv[i], proba[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    metrics_ci = {"accuracy_95ci": ci(accs), "roc_auc_95ci": ci(aucs)}
    print(f"Test accuracy 95% CI {metrics_ci['accuracy_95ci'][0]:.3f}-{metrics_ci['accuracy_95ci'][1]:.3f} | "
          f"ROC-AUC 95% CI {metrics_ci['roc_auc_95ci'][0]:.3f}-{metrics_ci['roc_auc_95ci'][1]:.3f}")
    brier = float(brier_score_loss(yte, proba))
    print(f"Brier score (lower = better calibrated probabilities): {brier:.3f}")
 
    # repeated CV of the winning pipeline on ALL data: a steadier estimate than one split
    # (mildly optimistic: the hyper-parameters were chosen using the training part of these rows)
    res = cross_validate(clone(best.best_estimator_), X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7),
                         scoring=["accuracy", "roc_auc", "recall"], n_jobs=1)
    rep_cv = {m: [float(res[f"test_{m}"].mean()), float(res[f"test_{m}"].std())] for m in ("accuracy", "roc_auc", "recall")}
    print("Repeated 5x5 CV (mean, std): " + "  ".join(f"{m}={v[0]:.3f}±{v[1]:.3f}" for m, v in rep_cv.items()))
 
    # threshold from out-of-fold TRAIN predictions only (Youden's J), then applied once to test
    oof = cross_val_predict(clone(best.best_estimator_), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(ytr, oof)
    tuned = float(thr[np.argmax(tpr - fpr)])
    tuned_metrics = at_threshold(yte, proba, tuned)
    print(f"\nTuned threshold {tuned:.3f}: " + "  ".join(
        f"{k}={tuned_metrics[k]:.3f}" for k in ("accuracy", "recall", "specificity", "f1")))
 
    # --- save artefacts
    Xtr_imp = pd.DataFrame(preproc.named_steps["imputer"].transform(Xtr), columns=FEATURES)
    joblib.dump(model, OUT / "diabetes_model.pkl")
    joblib.dump(preproc, OUT / "scaler.pkl")
    Xtr_imp.to_csv(OUT / "background.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps({
        "features": FEATURES, "model": best_name,
        "best_params": {k[5:]: v for k, v in best.best_params_.items()},
        "metrics": metrics, "metrics_ci": metrics_ci, "brier": brier,
        "repeated_cv_mean_std": rep_cv, "logreg_baseline": {"cv_roc_auc": lr_cv_auc, **lr_test},
        "tuned_threshold": tuned_metrics, "balanced_training": not a.no_balance,
        "n_train": len(Xtr), "n_test": len(Xte)}, indent=2, default=str))
 
    # --- baseline SHAP (global) + LIME sanity check on the trained model
    bg = shap.sample(preproc.transform(Xtr_imp.values), 100, random_state=0)
    if best_name == "XGBoost":  # report in probability units, same as RandomForest
        expl = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional",
                                  model_output="probability")
    else:
        expl = shap.TreeExplainer(model)
    sv = shap_matrix(expl, Xte_s)
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values()
    imp.sort_values(ascending=False).to_csv(OUT / "shap_global_importance.csv", header=["mean_abs_shap"])
    imp.plot.barh(color="#0284c7"); plt.xlabel("mean |SHAP| (probability)"); plt.title(f"{best_name}: global feature importance")
    plt.tight_layout(); plt.savefig(OUT / "shap_global_importance.png", dpi=120); plt.close()
    print("\nGlobal SHAP importance:\n", imp.sort_values(ascending=False).round(4).to_string())
 
    lime = LimeTabularExplainer(Xtr_imp.values, feature_names=FEATURES,
                                class_names=["No diabetes", "Diabetes"], random_state=42)
    row = preproc.named_steps["imputer"].transform(Xte.iloc[[0]])[0]
    ex = lime.explain_instance(row, lambda z: model.predict_proba(preproc.named_steps["scaler"].transform(z)),
                               num_features=4, num_samples=1000)
    print("\nLIME sanity check (1st test patient):", [(r, round(w, 3)) for r, w in ex.as_list()])
    print(f"\nSaved artefacts to {OUT}")
 
 
if __name__ == "__main__":
    main()
 
