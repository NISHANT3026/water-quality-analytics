"""
Machine-learning potability classifier.

Design choices made for real-world use (not just a leaderboard score):

* Several model families are compared with stratified k-fold CV; the best ROC-AUC wins.
* Missing lab results are imputed *inside* the pipeline with missing-indicator flags,
  so the model can be served on partial test panels without leakage.
* The decision threshold is tuned on out-of-fold predictions so that at most
  `max_false_safe_rate` of truly unsafe samples are predicted "potable" - calling
  contaminated water safe is far costlier than the reverse.
* When station IDs exist, a GroupKFold score estimates performance at *unseen
  locations* (random splits leak station signatures and overstate accuracy).
* The model is advisory. The final verdict combines it with the rule-based
  compliance gate: water failing any regulatory limit is never labelled safe.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GroupKFold, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .standards import ALL_PARAMETERS

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


def _candidates(random_state: int, pos_weight: float) -> Dict[str, Pipeline]:
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)
    c = {
        "Logistic Regression": Pipeline([("impute", imp()), ("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Random Forest": Pipeline([("impute", imp()),
                                   ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                                  class_weight="balanced_subsample",
                                                                  n_jobs=-1, random_state=random_state))]),
        "Hist Gradient Boosting": Pipeline([("impute", imp()),
                                            ("clf", HistGradientBoostingClassifier(
                                                max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, class_weight="balanced",
                                                random_state=random_state))]),
    }
    if HAS_XGB:
        c["XGBoost"] = Pipeline([("impute", imp()),
                                 ("clf", XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5,
                                                       subsample=0.85, colsample_bytree=0.85,
                                                       scale_pos_weight=pos_weight, eval_metric="logloss",
                                                       n_jobs=-1, random_state=random_state))])
    return c


@dataclass
class PotabilityModel:
    features: List[str] = field(default_factory=list)
    pipeline: Optional[Pipeline] = None
    model_name: str = ""
    threshold: float = 0.5
    metrics: dict = field(default_factory=dict)
    cv_results: dict = field(default_factory=dict)
    importance: Optional[pd.DataFrame] = None
    roc: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, df: pd.DataFrame, target: str = "Potability", test_size: float = 0.2,
              cv_folds: int = 5, max_false_safe_rate: float = 0.05, random_state: int = 42,
              models: Optional[List[str]] = None, verbose: bool = True) -> "PotabilityModel":
        data = df[df[target].notna()].copy()
        feats = [p for p in ALL_PARAMETERS if p in data.columns and data[p].notna().mean() > 0.2]
        X, y = data[feats], data[target].astype(int)
        groups = data["station_id"] if "station_id" in data.columns else None

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                                  random_state=random_state)
        pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        cands = _candidates(random_state, pos_weight)
        if models:
            cands = {k: v for k, v in cands.items() if k in models}
        skf = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)

        cv_results, oof_store = {}, {}
        for name, pipe in cands.items():
            t0 = time.time()
            oof = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
            cv_results[name] = dict(roc_auc=round(roc_auc_score(y_tr, oof), 4),
                                    pr_auc=round(average_precision_score(y_tr, oof), 4),
                                    f1_at_0_5=round(f1_score(y_tr, oof >= 0.5), 4),
                                    seconds=round(time.time() - t0, 1))
            oof_store[name] = oof
            if verbose:
                print(f"  CV  {name:<24} ROC-AUC={cv_results[name]['roc_auc']:.3f}  "
                      f"PR-AUC={cv_results[name]['pr_auc']:.3f}")
        best = max(cv_results, key=lambda k: cv_results[k]["roc_auc"])

        # threshold: smallest t s.t. P(pred potable | truly unsafe) <= max_false_safe_rate
        oof = oof_store[best]
        unsafe_scores = np.sort(oof[y_tr.to_numpy() == 0])
        if len(unsafe_scores):
            idx = int(np.ceil((1 - max_false_safe_rate) * len(unsafe_scores))) - 1
            thr = float(np.clip(unsafe_scores[max(idx, 0)] + 1e-6, 0.05, 0.99))
        else:
            thr = 0.5

        pipe = cands[best].fit(X_tr, y_tr)
        p_te = pipe.predict_proba(X_te)[:, 1]
        pred = (p_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        metrics = dict(
            model=best, threshold=round(thr, 4), test_size=int(len(y_te)),
            roc_auc=round(roc_auc_score(y_te, p_te), 4),
            pr_auc=round(average_precision_score(y_te, p_te), 4),
            accuracy=round(accuracy_score(y_te, pred), 4),
            precision_potable=round(precision_score(y_te, pred, zero_division=0), 4),
            recall_potable=round(recall_score(y_te, pred, zero_division=0), 4),
            f1_potable=round(f1_score(y_te, pred, zero_division=0), 4),
            false_safe_rate=round(float(fp / max(fp + tn, 1)), 4),     # unsafe water predicted potable
            confusion_matrix=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
            accuracy_at_0_5=round(accuracy_score(y_te, (p_te >= 0.5).astype(int)), 4),
        )
        if groups is not None and groups.nunique() >= cv_folds:
            g_tr = groups.loc[X_tr.index]
            goof = cross_val_predict(cands[best], X_tr, y_tr, cv=GroupKFold(cv_folds),
                                     groups=g_tr, method="predict_proba")[:, 1]
            metrics["unseen_location_roc_auc"] = round(roc_auc_score(y_tr, goof), 4)

        fpr, tpr, _ = roc_curve(y_te, p_te)
        pi = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                    random_state=random_state, n_jobs=-1)
        imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean,
                            "std": pi.importances_std}).sort_values("importance", ascending=False)
        model = cls(features=feats, pipeline=pipe, model_name=best, threshold=thr, metrics=metrics,
                    cv_results=cv_results, importance=imp,
                    roc=dict(fpr=fpr.tolist(), tpr=tpr.tolist()),
                    meta=dict(trained_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_train=int(len(y_tr)),
                              positive_rate=round(float(y.mean()), 4), target=target,
                              sklearn_version=sklearn.__version__,
                              max_false_safe_rate=max_false_safe_rate))
        if verbose:
            print(f"  Best: {best} | test ROC-AUC={metrics['roc_auc']:.3f} | threshold={thr:.3f} | "
                  f"false-safe rate={metrics['false_safe_rate']:.3f}")
        return model

    # ------------------------------------------------------------------ inference
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame({f: pd.to_numeric(df[f], errors="coerce") if f in df.columns else np.nan
                          for f in self.features}, index=df.index)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_proba(df)
        return pd.DataFrame({"ml_prob_potable": np.round(p, 4),
                             "ml_prediction": np.where(p >= self.threshold, "Potable", "Not potable")},
                            index=df.index)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, d / "potability_model.joblib")
        card = dict(model=self.model_name, features=self.features, threshold=self.threshold,
                    metrics=self.metrics, cv_results=self.cv_results, meta=self.meta,
                    feature_importance=self.importance.round(5).to_dict("records")
                    if self.importance is not None else [])
        (d / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
        return d / "potability_model.joblib"

    @staticmethod
    def load(path: str | Path) -> "PotabilityModel":
        p = Path(path)
        if p.is_dir():
            p = p / "potability_model.joblib"
        return joblib.load(p)


def final_verdict(compliance_safe: pd.Series, ml_pred: Optional[pd.Series] = None) -> pd.Series:
    """Combine regulatory gate with ML: rules can veto, ML can only add caution."""
    v = np.where(~compliance_safe.astype(bool), "UNSAFE - limit breached", "SAFE")
    if ml_pred is not None:
        v = np.where((v == "SAFE") & (ml_pred == "Not potable"), "REVIEW - model flags risk", v)
    return pd.Series(v, index=compliance_safe.index)
