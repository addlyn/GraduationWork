import time
import re
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

EXCEL_ILLEGAL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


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


def main():
    train_xlsx = Path("learningDataTrue.xlsx")
    geo_tskv = Path("geo-reviews-dataset-2023.tskv")
    n_to_classify = 500_000
    output_xlsx = Path(__file__).with_suffix(".xlsx").name

    df = pd.read_excel(train_xlsx)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"В {train_xlsx} должны быть столбцы {required}, найдено: {list(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=200_000,
        min_df=2,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
        max_features="sqrt",
    )

    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"Test size: {len(X_test)} | Accuracy: {acc:.2f}%")

    print_f1_per_class(y_test, y_pred)

    start = time.perf_counter()
    geo_df = read_tskv(geo_tskv, limit=n_to_classify)
    if "text" not in geo_df.columns:
        raise ValueError("В geo-reviews-dataset-2023.tskv не найдено поле 'text=' (ключ 'text').")

    geo_texts = geo_df["text"].fillna("").astype(str)

    geo_vec = vectorizer.transform(geo_texts)

    geo_pred = clf.predict(geo_vec)
    end = time.perf_counter()
    elapsed = end - start

    geo_df["predicted_label"] = geo_pred

    print(f"\nClassified geo-reviews-dataset-2023.tskv: {len(geo_df)} rows")
    print(f"Time spent on loading + classification of 500000 reviews: {elapsed:.4f} seconds")
    geo_df = geo_df.apply(lambda col: col.map(sanitize_excel_value) if col.dtype == object else col)
    geo_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")


if __name__ == "__main__":
    main()