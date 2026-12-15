import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from db import save_analysis_rows
from features import clean_text, extract_indicators, indicators_to_array

ARTIFACT_PATH = "artifacts.joblib"


def _find_text_column(df: pd.DataFrame) -> str:
    candidates = ["body", "text", "message", "content", "email", "subject"]
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not obj_cols:
        raise ValueError("No text column found in dataset.")
    return max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())


def _find_label_column(df: pd.DataFrame) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for name in ["label", "class", "target", "spam", "phishing"]:
        if name in lower_map:
            return lower_map[name]
    raise ValueError("No label column found in dataset.")


def _normalize_label(val) -> int:
    if isinstance(val, (int, float, np.integer, np.floating)):
        return 1 if int(val) == 1 else 0
    s = str(val).strip().lower()
    if s in {"1", "phishing", "phish", "spam", "malicious", "true", "yes"}:
        return 1
    return 0


def train_pipeline(csv_path: str, sample_size: int | None = None):
    df = pd.read_csv(csv_path)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    text_col = _find_text_column(df)
    label_col = _find_label_column(df)

    lower_map = {c.lower(): c for c in df.columns}
    if "subject" in lower_map and "body" in lower_map:
        subj = df[lower_map["subject"]].fillna("").astype(str)
        body = df[lower_map["body"]].fillna("").astype(str)
        raw_texts = (subj + " " + body).tolist()
    else:
        raw_texts = df[text_col].fillna("").astype(str).tolist()

    y = np.array([_normalize_label(v) for v in df[label_col]], dtype=int)
    cleaned_texts = [clean_text(t) for t in raw_texts]
    indicator_dicts = [extract_indicators(t) for t in raw_texts]
    meta_matrix = np.vstack([indicators_to_array(d) for d in indicator_dicts])

    indices = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, random_state=42, stratify=y
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    X_tfidf_train = vectorizer.fit_transform([cleaned_texts[i] for i in idx_train])
    X_tfidf_val = vectorizer.transform([cleaned_texts[i] for i in idx_val])
    X_tfidf_test = vectorizer.transform([cleaned_texts[i] for i in idx_test])

    scaler = StandardScaler(with_mean=False)
    X_meta_train = scaler.fit_transform(meta_matrix[idx_train])
    X_meta_val = scaler.transform(meta_matrix[idx_val])
    X_meta_test = scaler.transform(meta_matrix[idx_test])

    X_train = hstack([X_tfidf_train, X_meta_train]).tocsr()
    X_val = hstack([X_tfidf_val, X_meta_val]).tocsr()
    X_test = hstack([X_tfidf_test, X_meta_test]).tocsr()

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)

    val_probs = lr.predict_proba(X_val)[:, 1]
    best_thresh = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.25, 0.75, 51):
        preds = (val_probs >= t).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(t)

    print(f"Best validation threshold (LR): {best_thresh:.2f} (Val F1: {best_f1:.4f})\n")

    test_probs_lr = lr.predict_proba(X_test)[:, 1]
    test_preds_lr = (test_probs_lr >= best_thresh).astype(int)
    print("=== Logistic Regression (Tuned Threshold) ===")
    print(classification_report(y_test, test_preds_lr, digits=4, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds_lr).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn} | False Positive Rate={fpr:.4f}\n")

    test_preds_rf = rf.predict(X_test)
    print("=== Random Forest ===")
    print(classification_report(y_test, test_preds_rf, digits=4, zero_division=0))
    tn_r, fp_r, fn_r, tp_r = confusion_matrix(y_test, test_preds_rf).ravel()
    fpr_r = fp_r / (fp_r + tn_r) if (fp_r + tn_r) > 0 else 0.0
    print(f"TP={tp_r}, FP={fp_r}, TN={tn_r}, FN={fn_r} | False Positive Rate={fpr_r:.4f}")

    rows_to_save = []
    for pos, orig_idx in enumerate(idx_test):
        rows_to_save.append(
            {
                "row_index": int(orig_idx),
                "actual_label": int(y_test[pos]),
                "predicted_label": int(test_preds_lr[pos]),
                "phishing_probability": float(test_probs_lr[pos]),
                "model_name": "LogisticRegression_Tuned",
                "text_preview": cleaned_texts[orig_idx][:240],
                "features": indicator_dicts[orig_idx],
            }
        )
    save_analysis_rows(rows_to_save)

    bundle = {
        "vectorizer": vectorizer,
        "scaler": scaler,
        "lr_model": lr,
        "threshold": best_thresh,
    }
    joblib.dump(bundle, ARTIFACT_PATH)
    print(f"\nSaved trained model artifacts to {ARTIFACT_PATH}")


def scan_email(text: str):
    if not os.path.exists(ARTIFACT_PATH):
        raise FileNotFoundError(
            f"No trained model found at '{ARTIFACT_PATH}'. Run 'python cli.py train --data <file.csv>' first."
        )

    bundle = joblib.load(ARTIFACT_PATH)
    cleaned = clean_text(text)
    feats = extract_indicators(text)

    X_tfidf = bundle["vectorizer"].transform([cleaned])
    X_meta = bundle["scaler"].transform(indicators_to_array(feats))
    X = hstack([X_tfidf, X_meta]).tocsr()

    prob = float(bundle["lr_model"].predict_proba(X)[:, 1][0])
    threshold = float(bundle["threshold"])
    pred = int(prob >= threshold)

    save_analysis_rows(
        [
            {
                "row_index": None,
                "actual_label": None,
                "predicted_label": pred,
                "phishing_probability": prob,
                "model_name": "LogisticRegression_Tuned",
                "text_preview": cleaned[:240],
                "features": feats,
            }
        ]
    )

    verdict = "PHISHING / SPAM" if pred == 1 else "LEGITIMATE"
    print(f"Verdict: {verdict}")
    print(f"Phishing probability: {prob:.4f} (threshold: {threshold:.2f})")
    print(f"Indicators: {feats}")