import time
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

EXCEL_ILLEGAL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def sanitize_excel_value(value):
    if isinstance(value, str):
        return EXCEL_ILLEGAL_CHAR_RE.sub("", value)
    return value


def stratified_split(
    df: pd.DataFrame,
    label_col: str,
    test_size: float = 0.2,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    train_parts = []
    test_parts = []

    for label, g in df.groupby(label_col):
        g = g.sample(frac=1.0, random_state=rng)  # shuffle внутри класса
        n_test = max(1, int(round(len(g) * test_size)))
        test_parts.append(g.iloc[:n_test])
        train_parts.append(g.iloc[n_test:])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    return train_df, test_df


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


def main():
    train_xlsx = Path("learningDataTrue.xlsx")
    geo_tskv = Path("geo-reviews-dataset-2023.tskv")
    n_to_classify = 500_000
    output_xlsx = Path(__file__).with_suffix(".xlsx").name

    df = pd.read_excel(train_xlsx)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"В {train_xlsx} должны быть столбцы text и label. Найдено: {list(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip()

   train_df, test_df = stratified_split(df, "label", test_size=0.2, seed=42)

    X_train = train_df["text"].tolist()
    y_train = train_df["label"].tolist()
    X_test = test_df["text"].tolist()
    y_test = test_df["label"].tolist()

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="Accuracy",
        iterations=500,
        learning_rate=0.2,
        depth=6,
        random_seed=42,
        verbose=False,
        task_type="CPU",
        thread_count=-1
    )

    X_train_df = pd.DataFrame(X_train, columns=["text"])
    X_test_df = pd.DataFrame(X_test, columns=["text"])

    model.fit(
        X=X_train_df,
        y=y_train,
        eval_set=(X_test_df, y_test),
        text_features=["text"],
        use_best_model=True,
        early_stopping_rounds=50
    )

    y_true = pd.Series(y_test).astype(str).str.strip().to_numpy()

    y_pred = model.predict(X_test_df, prediction_type="Class")
    y_pred = pd.Series(y_pred.ravel()).astype(str).str.strip().to_numpy()

    acc = accuracy_score(y_true, y_pred) * 100
    print(f"Test size: {len(X_test)} | Accuracy: {acc:.2f}%")

    print_f1_per_class(y_true, y_pred)

    if not geo_tskv.exists():
        raise FileNotFoundError(f"Не найден файл: {geo_tskv}")

    t0_total = time.perf_counter()
    geo_df = read_tskv(geo_tskv, limit=n_to_classify)
    if "text" not in geo_df.columns:
        raise ValueError("В geo-reviews-dataset-2023.tskv не найдено поле 'text=' (ключ 'text').")

    geo_texts_df = pd.DataFrame(
        geo_df["text"].fillna("").astype(str),
        columns=["text"]
    )
    geo_pred = model.predict(geo_texts_df, prediction_type="Class")
    geo_df["predicted_label"] = pd.Series(geo_pred.ravel()).astype(str).str.strip().to_numpy()

    t1_total = time.perf_counter()

    print(f"\nClassified geo-reviews-dataset-2023.tskv: {len(geo_df)} rows")
    print(f"Time spent on loading + classification of 500000 reviews: {t1_total - t0_total:.4f} seconds")

    geo_df = geo_df.apply(lambda col: col.map(sanitize_excel_value) if col.dtype == object else col)
    geo_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")


if __name__ == "__main__":
    main()