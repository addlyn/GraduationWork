import time
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


TRAIN_XLSX = Path("learningDataTrue.xlsx")

USE_IMBALANCE = True  

BIG_DATA_PATH = Path("geo-reviews-dataset-2023.tskv")

N_TO_CLASSIFY = 500_000

TFIDF_MAX_FEATURES = 200_000
TFIDF_MIN_DF = 2
TFIDF_NGRAM_RANGE = (1, 2)

N_ESTIMATORS = 400
MAX_FEATURES = "sqrt"
RANDOM_STATE = 42
EXCEL_ILLEGAL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

def read_tskv_texts(path: Path, key: str = "text") -> np.ndarray:
    texts = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            val = None
            for p in parts:
                if p.startswith(key + "="):
                    val = p.split("=", 1)[1]
                    break
            if val is not None:
                texts.append(val)
    return np.asarray(texts, dtype=object)


def sanitize_excel_value(value):
    if isinstance(value, str):
        return EXCEL_ILLEGAL_CHAR_RE.sub("", value)
    return value


from typing import Optional


def print_f1_per_class(y_true, y_pred) -> None:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels_order = np.unique(np.concatenate([y_true, y_pred]))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, zero_division=0
    )

    print("\n=== F1 для каждого класса (на тестовых 20%) ===")
    for lbl, p, r, f, s in zip(labels_order, precision, recall, f1, support):
        print(f"{str(lbl):>12} | support={int(s):>3} | precision={p:.4f} | recall={r:.4f} | F1={f:.4f}")

    macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if int(np.sum(support)) > 0 else 0.0
    print(f"\nMacro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

def load_texts_from_big_dataset(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None

    suf = path.suffix.lower()
    try:
        if suf in (".xlsx", ".xls"):
            df = pd.read_excel(path)
            if "text" not in df.columns:
                raise ValueError(f"В {path.name} нет столбца 'text'")
            return df["text"].fillna("").astype(str).to_numpy(dtype=object)

        if suf == ".csv":
            df = pd.read_csv(path)
            if "text" not in df.columns:
                raise ValueError(f"В {path.name} нет столбца 'text'")
            return df["text"].fillna("").astype(str).to_numpy(dtype=object)

        if suf == ".tskv":
            arr = read_tskv_texts(path, key="text")
            if arr.size == 0:
                raise ValueError(f"В {path.name} не найдено строк с 'text='")
            return arr

        raise ValueError(f"Формат {suf} не поддержан. Используй .xlsx/.csv/.tskv")

    except Exception as e:
        print(f"[WARN] Не удалось прочитать BIG_DATA_PATH ({path}): {e}")
        return None


def take_exact_n_texts(texts: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    texts = np.asarray(texts, dtype=object)
    m = len(texts)
    if m == 0:
        raise ValueError("Пустой список текстов для классификации.")

    if m >= n:
        return texts[:n]

    rng = np.random.default_rng(seed)
    idx = rng.choice(m, size=n, replace=True)
    return texts[idx]


def main():
    train_df = pd.read_excel(TRAIN_XLSX)
    if not {"text", "label"}.issubset(train_df.columns):
        raise ValueError(
            f"В {TRAIN_XLSX.name} должны быть столбцы text и label. "
            f"Найдено: {list(train_df.columns)}"
        )

    train_df = train_df[["text", "label"]].dropna().copy()
    train_df["text"] = train_df["text"].astype(str)
    train_df["label"] = train_df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        train_df["text"],
        train_df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=train_df["label"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    class_weight = "balanced_subsample" if USE_IMBALANCE else None

    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight,
        max_features=MAX_FEATURES,
        bootstrap=True,
    )

    rf.fit(X_train_vec, y_train)

    y_pred = rf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred) * 100.0

    print("========== RANDOM FOREST RESULTS ==========")
    print(f"Train file: {TRAIN_XLSX}")
    print(f"Imbalance handling (class_weight): {class_weight}")
    print(f"Accuracy on 20% test split: {acc:.2f}%")
    print_f1_per_class(y_test, y_pred)

    t0 = time.perf_counter()
    big_texts = load_texts_from_big_dataset(BIG_DATA_PATH)
    if big_texts is None:
        print("\n[INFO] BIG_DATA_PATH не найден/не прочитан — беру тексты из TRAIN_XLSX и повторяю до 500000.")
        big_texts = train_df["text"].to_numpy(dtype=object)
        source_name = str(TRAIN_XLSX)
    else:
        source_name = str(BIG_DATA_PATH)

    texts_500k = take_exact_n_texts(big_texts, N_TO_CLASSIFY, seed=RANDOM_STATE)
    output_xlsx = Path(__file__).with_suffix(".xlsx").name

    X_500k_vec = vectorizer.transform(texts_500k)
    pred_500k = rf.predict(X_500k_vec)
    t1 = time.perf_counter()
    elapsed = t1 - t0

    print("\n========== 500000 CLASSIFICATION TIMING ==========")
    print(f"Texts source: {source_name}")
    print(f"Classified reviews: {N_TO_CLASSIFY}")
    print(f"Time spent on loading + classification of 500000 reviews: {elapsed:.4f} seconds")

    results_500k_df = pd.DataFrame({
        "text": texts_500k,
        "predicted_label": pred_500k,
    })
    results_500k_df = results_500k_df.apply(
        lambda col: col.map(sanitize_excel_value) if col.dtype == object else col
    )
    results_500k_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")


if __name__ == "__main__":
    main()