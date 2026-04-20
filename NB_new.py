# naive_bayes_reviews.py
# Реализация наивного байесовского классификатора (Multinomial NB) “с нуля”
# 1) Обучение на 80% learningDataTrue.xlsx (text, label)
# 2) Классификация 20% и расчёт точности + F1 (macro и weighted)
# 3) Классификация geo-reviews-dataset-2023.tskv (поле text=...)
# 4) Вывод времени, ушедшего на классификацию geo-reviews-dataset-2023.tskv

import numpy as np
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# -----------------------------
# Токенизация (простая, RU/EN)
# -----------------------------
TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+", re.UNICODE)
EXCEL_ILLEGAL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

def tokenize(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return [t.lower() for t in TOKEN_RE.findall(text)]


def sanitize_excel_value(value):
    if isinstance(value, str):
        return EXCEL_ILLEGAL_CHAR_RE.sub("", value)
    return value


# -----------------------------
# F1 score (macro/weighted) — реализация “с нуля”
# -----------------------------
def f1_scores(y_true: List[str], y_pred: List[str]) -> Tuple[float, float, Dict[str, Dict[str, float]]]:
    """
    Возвращает:
      macro_f1, weighted_f1, per_class_metrics
    per_class_metrics[class] = {"precision":..., "recall":..., "f1":..., "support":...}
    """
    assert len(y_true) == len(y_pred)

    labels = sorted(set(y_true) | set(y_pred))
    per_class = {}

    macro_sum = 0.0
    total_support = 0
    weighted_sum = 0.0

    for c in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        support = sum(1 for yt in y_true if yt == c)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        }

        macro_sum += f1
        total_support += support
        weighted_sum += f1 * support

    macro_f1 = macro_sum / len(labels) if labels else 0.0
    weighted_f1 = weighted_sum / total_support if total_support > 0 else 0.0
    return macro_f1, weighted_f1, per_class


# -----------------------------
# Multinomial Naive Bayes
# -----------------------------
@dataclass
class NBModel:
    classes: List[str]
    log_prior: Dict[str, float]
    log_prob_w_given_c: Dict[str, Dict[str, float]]  # class -> word -> log P(word|class)
    log_prob_unk_given_c: Dict[str, float]           # class -> log P(unk|class)
    vocab: set


class MultinomialNB:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.model: Optional[NBModel] = None

    def fit(self, texts: List[str], labels: List[str]) -> NBModel:
        assert len(texts) == len(labels), "texts and labels must be same length"
        n = len(labels)
        classes = sorted(set(labels))

        # priors
        class_counts = Counter(labels)
        log_prior = {c: math.log(class_counts[c] / n) for c in classes}

        # counts per class
        word_counts_by_class: Dict[str, Counter] = {c: Counter() for c in classes}
        total_words_by_class: Dict[str, int] = {c: 0 for c in classes}
        vocab = set()

        for text, y in zip(texts, labels):
            toks = tokenize(text)
            if not toks:
                continue
            wc = Counter(toks)
            word_counts_by_class[y].update(wc)
            total_words_by_class[y] += sum(wc.values())
            vocab.update(wc.keys())

        V = len(vocab)
        log_prob_w_given_c: Dict[str, Dict[str, float]] = {c: {} for c in classes}
        log_prob_unk_given_c: Dict[str, float] = {}

        for c in classes:
            denom = total_words_by_class[c] + self.alpha * V
            log_prob_unk_given_c[c] = math.log(self.alpha / denom) if denom > 0 else float("-inf")
            for w in vocab:
                num = word_counts_by_class[c][w] + self.alpha
                log_prob_w_given_c[c][w] = math.log(num / denom) if denom > 0 else float("-inf")

        self.model = NBModel(
            classes=classes,
            log_prior=log_prior,
            log_prob_w_given_c=log_prob_w_given_c,
            log_prob_unk_given_c=log_prob_unk_given_c,
            vocab=vocab,
        )
        return self.model

    def predict_one(self, text: str) -> str:
        assert self.model is not None, "Model not fitted"
        toks = tokenize(text)
        tok_counts = Counter(toks)

        best_c = None
        best_score = float("-inf")

        for c in self.model.classes:
            score = self.model.log_prior[c]
            lpw = self.model.log_prob_w_given_c[c]
            lunk = self.model.log_prob_unk_given_c[c]
            for w, k in tok_counts.items():
                score += k * (lpw.get(w, lunk))
            if score > best_score:
                best_score = score
                best_c = c

        return best_c if best_c is not None else self.model.classes[0]

    def predict(self, texts: List[str]) -> List[str]:
        return [self.predict_one(t) for t in texts]


# -----------------------------
# Train/test split (стратифицированный)
# -----------------------------
def stratified_split(
    df: pd.DataFrame,
    label_col: str,
    test_size: float = 0.2,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    parts_train = []
    parts_test = []

    for label, g in df.groupby(label_col):
        g = g.sample(frac=1.0, random_state=rng)  # shuffle within class
        n_test = max(1, int(round(len(g) * test_size)))
        parts_test.append(g.iloc[:n_test])
        parts_train.append(g.iloc[n_test:])

    train_df = pd.concat(parts_train, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    test_df = pd.concat(parts_test, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    return train_df, test_df


# -----------------------------
# TSKV parsing (tab-separated key=value)
# -----------------------------
def read_tskv(path: Path, limit: Optional[int] = None) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if limit is not None and len(rows) >= limit:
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
    # Пути к файлам (поменяйте при необходимости)
    train_xlsx = Path("learningDataTrue.xlsx")  # или learningDataTrue_balanced.xlsx
    geo_tskv = Path("geo-reviews-dataset-2023.tskv")
    n_to_classify = 500_000
    output_xlsx = Path(__file__).with_suffix(".xlsx").name

    # 1) Читаем Excel и проверяем столбцы
    df = pd.read_excel(train_xlsx)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"В {train_xlsx} должны быть столбцы {required}, найдено: {list(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    # 2) 80/20 split (стратифицированно)
    train_df, test_df = stratified_split(df, "label", test_size=0.2, seed=42)

    # 3) Обучение NB
    nb = MultinomialNB(alpha=1.0)
    nb.fit(train_df["text"].tolist(), train_df["label"].tolist())

    # 4) Классификация теста и метрики (Accuracy + F1)
    y_true = test_df["label"].tolist()
    y_pred = nb.predict(test_df["text"].tolist())

    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = correct / len(y_true) * 100 if y_true else 0.0

    macro_f1, weighted_f1, per_class = f1_scores(y_true, y_pred)

    print("========== NAIVE BAYES RESULTS (TEST 20%) ==========")
    print(f"Train file: {train_xlsx}")
    print(f"Test size: {len(test_df)}")
    print(f"Accuracy: {acc:.2f}% ({correct}/{len(test_df)})")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    print("\nPer-class metrics:")
    for c in sorted(per_class.keys()):
        m = per_class[c]
        print(
            f"  {c:>10} | support={m['support']:>3} | "
            f"precision={m['precision']:.4f} | recall={m['recall']:.4f} | f1={m['f1']:.4f}"
        )

    # 5) Переходим к большому датасету и сразу запускаем таймер.
    # Засекаем весь этап: чтение первых 500000 отзывов + их классификацию.
    start = time.perf_counter()
    geo_df = read_tskv(geo_tskv, limit=n_to_classify)
    if "text" not in geo_df.columns:
        raise ValueError("В geo-reviews-dataset-2023.tskv не найдено поле 'text=' (ключ 'text').")

    geo_texts = geo_df["text"].fillna("").astype(str).tolist()
    geo_pred = nb.predict(geo_texts)
    end = time.perf_counter()
    elapsed = end - start

    geo_df["predicted_label"] = geo_pred

    print("\n========== GEO DATASET CLASSIFICATION ==========")
    print(f"Classified geo-reviews-dataset-2023.tskv: {len(geo_df)} rows")
    print(f"Time spent on loading + classification of 500000 reviews: {elapsed:.4f} seconds")
    geo_df = geo_df.apply(lambda col: col.map(sanitize_excel_value) if col.dtype == object else col)
    geo_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")

if __name__ == "__main__":
    main()