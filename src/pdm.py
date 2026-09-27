"""Предиктивное обслуживание (PdM) магистральных маршрутизаторов.

По телеметрии за последние сутки (температура и ее тренд, загрузка CPU и памяти,
корректируемые ошибки памяти ECC) и погоде модель оценивает вероятность отказа
устройства в ближайшие 72 часа. На выходе - план профилактических работ
для инженеров, отсортированный по риску.

Запуск: ``python -m src.pdm``
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

REGIONS = ["Центр", "Северо-Запад", "Волга", "Юг", "Урал", "Сибирь", "Дальний Восток"]
VENDORS = ["Huawei", "Cisco", "Juniper", "Элтекс", "B4COM"]
CAT_FEATURES = ["region", "vendor"]
ALERT = 0.3  # вероятность отказа, начиная с которой устройство попадает в план работ


def make_dataset(n: int = 20_000, seed: int = 7) -> pd.DataFrame:
    """Генерирует синтетическую суточную телеметрию маршрутизаторов.

    Args:
        n: число устройств.
        seed: зерно генератора случайных чисел.

    Returns:
        DataFrame с признаками и столбцом ``failure_72h`` (1 = отказ в течение 72 ч).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "device_id": [f"RTR-{i:05d}" for i in range(n)],
        "region": rng.choice(REGIONS, n),
        "vendor": rng.choice(VENDORS, n),
        "age_years": rng.uniform(0, 12, n).round(1),
        "temp_mean_c": rng.normal(55, 7, n).round(1),
        "temp_trend_c_per_day": rng.normal(0, 1.2, n).round(2),
        "cpu_load_pct": rng.beta(2, 4, n).round(3) * 100,
        "mem_load_pct": rng.beta(3, 3, n).round(3) * 100,
        "ecc_errors_24h": rng.negative_binomial(1, 0.3, n),
        "ecc_trend_per_day": rng.normal(0, 2, n).round(1),
        "outside_temp_c": rng.normal(10, 15, n).round(1),
    }).set_index("device_id")

    logit = (
        -8.0
        + 0.2 * (df["temp_mean_c"] - 55)
        + 1.8 * df["temp_trend_c_per_day"]
        + 0.25 * df["ecc_errors_24h"]
        + 0.8 * df["ecc_trend_per_day"]
        + 0.04 * (df["cpu_load_pct"] - 35)
        + 0.25 * df["age_years"]
        + 0.05 * np.abs(df["outside_temp_c"] - 10)
    )
    df["failure_72h"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def train(df: pd.DataFrame, seed: int = 7) -> tuple[CatBoostClassifier, dict]:
    """Обучает CatBoost и считает метрики на отложенной выборке (25%).

    Returns:
        Модель и словарь метрик: AUC-ROC, доля предсказанных отказов (recall)
        и доля ложных срабатываний среди тревог при пороге ``ALERT``.
    """
    X, y = df.drop(columns="failure_72h"), df["failure_72h"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    model = CatBoostClassifier(
        iterations=400, depth=5, learning_rate=0.05, cat_features=CAT_FEATURES,
        random_seed=seed, verbose=False, allow_writing_files=False,
    )
    model.fit(X_tr, y_tr, eval_set=(X_te, y_te))
    proba = model.predict_proba(X_te)[:, 1]
    _, fp, fn, tp = confusion_matrix(y_te, proba > ALERT).ravel()
    metrics = {
        "auc_roc": roc_auc_score(y_te, proba),
        "failures_caught": tp / (tp + fn),
        "false_alarm_share": fp / max(tp + fp, 1),
    }
    return model, metrics


def maintenance_plan(model: CatBoostClassifier, telemetry: pd.DataFrame) -> pd.DataFrame:
    """План профилактических работ: устройства с риском отказа выше ``ALERT``.

    Args:
        model: обученная модель.
        telemetry: телеметрия устройств (индекс = ID устройства).

    Returns:
        Устройства, отсортированные по убыванию вероятности отказа.
    """
    plan = telemetry[["region", "vendor", "temp_mean_c", "temp_trend_c_per_day", "ecc_errors_24h"]].copy()
    plan["failure_proba"] = model.predict_proba(telemetry[model.feature_names_])[:, 1].round(3)
    return plan[plan["failure_proba"] > ALERT].sort_values("failure_proba", ascending=False)


if __name__ == "__main__":
    data = make_dataset()
    model, metrics = train(data)
    print("PdM, метрики на отложенной выборке:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")
    plan = maintenance_plan(model, data.drop(columns="failure_72h"))
    print(f"\nПлан профилактических работ: {len(plan)} устройств, первые 10:")
    print(plan.head(10).to_string())
