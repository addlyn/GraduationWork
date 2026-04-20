# RF_char_word_imbalance_500k.py
# Один файл под твои условия:
# 1) Excel (text, label) -> split 80/20 -> обучение RandomForest
# 2) Точность (accuracy) на 20% тесте
# 3) Затем классификация 500000 отзывов из большого датасета и замер времени (PREDICT ONLY)
#
# Фичи:
# - word TF-IDF (1,2)
# - char_wb TF-IDF (3,5)
# -> объединение через hstack
#
# Переключатель дисбаланса:
# USE_IMBALANCE = True  -> class_weight="balanced_subsample"
# USE_IMBALANCE = False -> class_weight=None

import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


TRAIN_XLSX = Path("learningDataTrue.xlsx")


BIG_DATA_PATH = Path("geo-reviews-dataset-2023.tskv")

USE_IMBALANCE = True

N_TO_CLASSIFY = 500_000

WORD_NGRAM = (1, 2)
CHAR_NGRAM = (3, 5)

WORD_MAX_FEATURES = 120_000
CHAR_MAX_FEATURES = 80_000

WORD_MIN_DF = 2
CHAR_MIN_DF = 2

N_ESTIMATORS = 600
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


def read_tskv(path: Path, limit: int = 500_000) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if len(rows) >= limit:
                break
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            row = {}
            for kv in fields:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    row[k] = v
                else:
                    row[kv] = ""
            rows.append(row)
    return pd.DataFrame(rows)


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


from typing import Optional

def load_big_texts(path: Path) -> Optional[np.ndarray]:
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

        raise ValueError(f"Формат {suf} не поддержан (нужно .tskv/.xlsx/.csv)")

    except Exception as e:
        print(f"[WARN] Не удалось прочитать {path}: {e}")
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
    df = pd.read_excel(TRAIN_XLSX)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"В {TRAIN_XLSX.name} нужны столбцы text и label. Есть: {list(df.columns)}")

    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=WORD_NGRAM,
        lowercase=True,
        min_df=WORD_MIN_DF,
        max_features=WORD_MAX_FEATURES,
        sublinear_tf=True,
    )

    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=CHAR_NGRAM,
        lowercase=True,
        min_df=CHAR_MIN_DF,
        max_features=CHAR_MAX_FEATURES,
        sublinear_tf=True,
    )

    X_train_word = word_vec.fit_transform(X_train)
    X_train_char = char_vec.fit_transform(X_train)
    X_train_all = hstack([X_train_word, X_train_char]).tocsr()

    X_test_word = word_vec.transform(X_test)
    X_test_char = char_vec.transform(X_test)
    X_test_all = hstack([X_test_word, X_test_char]).tocsr()

    class_weight = "balanced_subsample" if USE_IMBALANCE else None

    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight,
        max_features=MAX_FEATURES,
        bootstrap=True,
        min_samples_leaf=2,
        max_depth=50,
    )

    rf.fit(X_train_all, y_train)

    y_pred = rf.predict(X_test_all)
    acc = accuracy_score(y_test, y_pred) * 100.0

    print("========== RANDOM FOREST RESULTS ==========")
    print(f"Train file: {TRAIN_XLSX}")
    print(f"Imbalance handling (class_weight): {class_weight}")
    print(f"Accuracy on 20% test split: {acc:.2f}%")
    print_f1_per_class(y_test, y_pred)

    start = time.perf_counter()
    geo_df = read_tskv(BIG_DATA_PATH, limit=N_TO_CLASSIFY)
    output_xlsx = Path(__file__).with_suffix(".xlsx").name
    if "text" not in geo_df.columns:
        raise ValueError("В geo-reviews-dataset-2023.tskv не найдено поле 'text=' (ключ 'text').")

    geo_texts = geo_df["text"].fillna("").astype(str)

    X_500k_word = word_vec.transform(geo_texts)
    X_500k_char = char_vec.transform(geo_texts)
    X_500k_all = hstack([X_500k_word, X_500k_char]).tocsr()
    geo_pred = rf.predict(X_500k_all)
    end = time.perf_counter()
    elapsed = end - start
    geo_df["predicted_label"] = geo_pred

    print("\n========== 500000 CLASSIFICATION TIMING ==========")
    print(f"Texts source: {BIG_DATA_PATH}")
    print(f"Classified reviews: {len(geo_df)}")
    print(f"Time spent on loading + classification of 500000 reviews: {elapsed:.4f} seconds")
    geo_df = geo_df.apply(lambda col: col.map(sanitize_excel_value) if col.dtype == object else col)
    geo_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")


if __name__ == "__main__":
    main()