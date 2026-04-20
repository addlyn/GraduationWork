import re
import time
from pathlib import Path
from typing import Iterator, List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

TRAIN_XLSX = Path("learningDataTrue.xlsx")   
GEO_TSKV = Path("geo-reviews-dataset-2023.tskv")

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

N_TO_CLASSIFY = 500_000
BATCH_SIZE = 10_000
RANDOM_STATE = 42

RUN_ALL_VARIANTS = True


SELECTED_VARIANT = "v1_base"

EFFECTIVE_NUMBER_BETA = 0.999


VARIANTS: Dict[str, Dict[str, Any]] = {
    "v1_base": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "iterations": 500,
        "learning_rate": 0.2,
        "depth": 6,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v2_balanced": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "Balanced",
        "iterations": 500,
        "learning_rate": 0.2,
        "depth": 6,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v3_sqrt_balanced": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "SqrtBalanced",
        "iterations": 500,
        "learning_rate": 0.2,
        "depth": 6,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v4_balanced_soft": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "Balanced",
        "iterations": 800,
        "learning_rate": 0.05,
        "depth": 5,
        "l2_leaf_reg": 5,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v5_balanced_regularized": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "Balanced",
        "iterations": 700,
        "learning_rate": 0.07,
        "depth": 4,
        "l2_leaf_reg": 8,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v6_manual_weights": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "iterations": 500,
        "learning_rate": 0.2,
        "depth": 6,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v7_balanced_deeper": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "Balanced",
        "iterations": 700,
        "learning_rate": 0.08,
        "depth": 7,
        "l2_leaf_reg": 4,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

    "v8_balanced_stable": {
        "loss_function": "MultiClass",
        "eval_metric": "Accuracy",
        "auto_class_weights": "Balanced",
        "iterations": 1000,
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 10,
        "random_seed": RANDOM_STATE,
        "verbose": False,
        "task_type": "CPU",
        "thread_count": -1,
    },

}


VARIANT_LABELS: Dict[str, str] = {
    "v1_base": "Базовый",
    "v2_balanced": "1",
    "v3_sqrt_balanced": "2",
    "v4_balanced_soft": "3",
    "v5_balanced_regularized": "4",
    "v6_manual_weights": "5",
    "v7_balanced_deeper": "6",
    "v8_balanced_stable": "7",
}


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
        g = g.sample(frac=1.0, random_state=rng)
        n_test = max(1, int(round(len(g) * test_size)))
        test_parts.append(g.iloc[:n_test])
        train_parts.append(g.iloc[n_test:])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    return train_df, test_df


TEXT_RE = re.compile(r"(?:^|\t)text=([^\t]*)")
EXCEL_ILLEGAL_CHAR_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def iter_tskv_texts(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TEXT_RE.search(line)
            yield m.group(1) if m else ""


def batched(iterator: Iterator[str], batch_size: int) -> Iterator[List[str]]:
    batch = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def sanitize_text_for_excel(value: Any) -> Any:
    if isinstance(value, str):
        return EXCEL_ILLEGAL_CHAR_RE.sub("", value)
    return value


def normalize_class_weights(raw_weights: Dict[str, float]) -> Dict[str, float]:
    mean_weight = float(np.mean(list(raw_weights.values())))
    return {cls: weight / mean_weight for cls, weight in raw_weights.items()}


def inverse_frequency_class_weights(class_counts: Dict[str, int]) -> Dict[str, float]:
    total = float(sum(class_counts.values()))
    n_classes = float(len(class_counts))
    raw_weights = {
        cls: total / (n_classes * count)
        for cls, count in class_counts.items()
        if count > 0
    }
    return normalize_class_weights(raw_weights)


def effective_number_class_weights(
    class_counts: Dict[str, int],
    beta: float = EFFECTIVE_NUMBER_BETA
) -> Dict[str, float]:
    raw_weights = {}
    for cls, count in class_counts.items():
        denominator = 1.0 - beta ** count
        raw_weights[cls] = ((1.0 - beta) / denominator) if denominator > 0 else 1.0
    return normalize_class_weights(raw_weights)


def print_model_params(params: Dict[str, Any]) -> None:
    ordered_keys = [
        "loss_function",
        "eval_metric",
        "auto_class_weights",
        "class_weights",
        "iterations",
        "learning_rate",
        "depth",
        "l2_leaf_reg",
        "random_seed",
        "verbose",
        "task_type",
        "thread_count",
    ]

    print("\nГиперпараметры:")
    for key in ordered_keys:
        if key in params:
            print(f"  {key}: {params[key]}")
        elif key == "l2_leaf_reg":
            print("  l2_leaf_reg: default (CatBoost)")


def make_variant_output_filename(variant_label: str) -> str:
    safe_label = re.sub(r'[\\/:*?"<>|]+', "_", str(variant_label)).strip()
    safe_label = safe_label.replace(" ", "_")
    stem = Path(__file__).stem
    return f"{stem}_{safe_label}.xlsx"


def compute_metrics(y_true, y_pred) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels_order = np.unique(np.concatenate([y_true, y_pred]))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, zero_division=0
    )

    metrics_by_class = {}
    for lbl, p, r, f, s in zip(labels_order, precision, recall, f1, support):
        metrics_by_class[str(lbl)] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }

    macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if int(np.sum(support)) > 0 else 0.0
    acc = float(accuracy_score(y_true, y_pred) * 100)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "metrics_by_class": metrics_by_class,
    }


def print_metrics(metrics: Dict[str, Any]) -> None:
    print(f"\nAccuracy: {metrics['accuracy']:.2f}%")
    print("\n=== F1 для каждого класса (на тестовых 20%) ===")
    for class_name, values in metrics["metrics_by_class"].items():
        print(
            f"{class_name:>12} | "
            f"support={values['support']:>3} | "
            f"precision={values['precision']:.4f} | "
            f"recall={values['recall']:.4f} | "
            f"F1={values['f1']:.4f}"
        )
    print(f"\nMacro-F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")


def build_model_params(
    variant_name: str,
    class_order: List[str],
    class_counts: Dict[str, int]
) -> Tuple[Dict[str, Any], Optional[Dict[str, float]]]:
    params = VARIANTS[variant_name].copy()
    applied_weights = None

    if variant_name == "v6_manual_weights":
        applied_weights = inverse_frequency_class_weights(class_counts)
        class_weights = [applied_weights[cls] for cls in class_order]
        params["class_weights"] = class_weights

    return params, applied_weights


def run_variant(
    variant_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    geo_tskv: Path
) -> Dict[str, Any]:
    variant_label = VARIANT_LABELS[variant_name]

    print("\n" + "=" * 90)
    print(f"ВАРИАНТ: {variant_label}")
    print("=" * 90)

    X_train = train_df[TEXT_COLUMN].tolist()
    y_train = train_df[LABEL_COLUMN].tolist()
    X_test = test_df[TEXT_COLUMN].tolist()
    y_test = test_df[LABEL_COLUMN].tolist()

    class_order = sorted(train_df[LABEL_COLUMN].unique().tolist())
    class_counts = train_df[LABEL_COLUMN].value_counts().sort_index().to_dict()
    params, applied_weights = build_model_params(variant_name, class_order, class_counts)

    print_model_params(params)

    if applied_weights is not None:
        print("\nЯвно рассчитанные веса классов:")
        for cls in class_order:
            print(f"  {cls}: {applied_weights[cls]:.6f}")

    model = CatBoostClassifier(**params)

    X_train_df = pd.DataFrame(X_train, columns=[TEXT_COLUMN])
    X_test_df = pd.DataFrame(X_test, columns=[TEXT_COLUMN])

    model.fit(
        X=X_train_df,
        y=y_train,
        eval_set=(X_test_df, y_test),
        text_features=[TEXT_COLUMN],
        use_best_model=True,
        early_stopping_rounds=50
    )

    y_true = pd.Series(y_test).astype(str).str.strip().to_numpy()
    y_pred = model.predict(X_test_df, prediction_type="Class")
    y_pred = pd.Series(y_pred.ravel()).astype(str).str.strip().to_numpy()

    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics)

    if not geo_tskv.exists():
        raise FileNotFoundError(f"Не найден файл: {geo_tskv}")

    total = 0
    predict_seconds = 0.0
    classified_texts: List[str] = []
    predicted_labels: List[str] = []
    t0_total = time.perf_counter()

    for i, batch in enumerate(batched(iter_tskv_texts(geo_tskv), BATCH_SIZE), start=1):
        if total >= N_TO_CLASSIFY:
            break

        need = N_TO_CLASSIFY - total
        if len(batch) > need:
            batch = batch[:need]

        batch_df = pd.DataFrame(batch, columns=[TEXT_COLUMN])

        t_pred0 = time.perf_counter()
        batch_pred = model.predict(batch_df, prediction_type="Class")
        t_pred1 = time.perf_counter()
        predict_seconds += (t_pred1 - t_pred0)

        batch_pred_flat = pd.Series(batch_pred.ravel()).astype(str).str.strip().tolist()
        classified_texts.extend(batch)
        predicted_labels.extend(batch_pred_flat)

        total += len(batch)

    t1_total = time.perf_counter()
    end_to_end_seconds = t1_total - t0_total

    print(f"\nClassified reviews: {total}")
    print(f"Time spent on classification (end-to-end): {end_to_end_seconds:.4f} seconds")
    print(f"Time spent on classification (predict only): {predict_seconds:.4f} seconds")

    output_xlsx = make_variant_output_filename(variant_label)
    variant_results_df = pd.DataFrame({
        TEXT_COLUMN: classified_texts,
        "predicted_label": predicted_labels,
    })
    variant_results_df[TEXT_COLUMN] = variant_results_df[TEXT_COLUMN].map(sanitize_text_for_excel)
    variant_results_df["predicted_label"] = variant_results_df["predicted_label"].map(sanitize_text_for_excel)
    variant_results_df.to_excel(output_xlsx, index=False)
    print(f"Saved 500000 classification results to: {output_xlsx}")

    result = {
        "variant": variant_label,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "time_end_to_end": end_to_end_seconds,
        "time_predict_only": predict_seconds,
    }

    for cls in ["positive", "negative", "neutral"]:
        result[f"f1_{cls}"] = metrics["metrics_by_class"].get(cls, {}).get("f1", np.nan)

    return result


def main():
    df = pd.read_excel(TRAIN_XLSX)
    if not {TEXT_COLUMN, LABEL_COLUMN}.issubset(df.columns):
        raise ValueError(
            f"В {TRAIN_XLSX} должны быть столбцы '{TEXT_COLUMN}' и '{LABEL_COLUMN}'. "
            f"Найдено: {list(df.columns)}"
        )

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna().copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip()

    print("=" * 90)
    print("ИНФОРМАЦИЯ О ДАННЫХ")
    print("=" * 90)
    print(f"Всего объектов: {len(df)}")
    print("\nРаспределение классов:")
    print(df[LABEL_COLUMN].value_counts())
    class_counts = df[LABEL_COLUMN].value_counts()
    imbalance_ratio = class_counts.max() / class_counts.min()
    print(f"\nКоэффициент дисбаланса (max_count / min_count): {imbalance_ratio:.4f}")
    print(
        "Интерпретация: чем выше этот коэффициент, тем сильнее смещение "
        "эмпирического распределения в сторону мажоритарного класса."
    )

    train_df, test_df = stratified_split(df, LABEL_COLUMN, test_size=0.2, seed=RANDOM_STATE)

    print(f"\nРазмер train: {len(train_df)}")
    print(f"Размер test : {len(test_df)}")

    if RUN_ALL_VARIANTS:
        variants_to_run = list(VARIANTS.keys())
    else:
        variants_to_run = [SELECTED_VARIANT]

    all_results = []
    for variant_name in variants_to_run:
        result = run_variant(variant_name, train_df, test_df, GEO_TSKV)
        all_results.append(result)

    print("\n" + "=" * 90)
    print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА")
    print("=" * 90)

    results_df = pd.DataFrame(all_results)
    columns_order = [
        "variant",
        "accuracy",
        "f1_positive",
        "f1_negative",
        "f1_neutral",
        "macro_f1",
        "weighted_f1",
        "time_end_to_end",
        "time_predict_only",
    ]
    results_df = results_df[columns_order]
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    main()