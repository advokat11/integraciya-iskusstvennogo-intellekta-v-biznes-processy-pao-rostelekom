"""Прогнозирование оттока абонентов B2C (churn prediction) с объяснением прогноза.

Модель: градиентный бустинг CatBoost. Объяснение: SHAP-значения, которые
CatBoost считает сам (``type="ShapValues"``), превращаются в текст для карточки
клиента в CRM: вероятность ухода, главные факторы риска и рекомендуемое действие.

Запуск: ``python -m src.churn``
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

REGIONS = ["Центр", "Северо-Запад", "Волга", "Юг", "Урал", "Сибирь", "Дальний Восток"]
TARIFFS = ["Базовый", "Оптимальный", "Премиум"]
CAT_FEATURES = ["region", "tariff"]
HIGH_RISK = 0.85  # порог группы высокого риска, как в пилоте

# Текст фактора риска для карточки клиента: признак -> шаблон.
FACTOR_TEXT = {
    "wink_activity_change": "активность в Wink изменилась на {:+.0f}% за месяц",
    "negative_calls_30d": "негативных обращений в поддержку за 30 дней: {:.0f}",
    "speed_complaints_30d": "жалоб на скорость интернета за 30 дней: {:.0f}",
    "competitor_offer": "в доме доступна акция конкурента «Интернет+ТВ»",
    "debt_rub": "задолженность {:.0f} ₽",
    "late_payments_6m": "просрочек оплаты за 6 месяцев: {:.0f}",
    "tenure_months": "срок обслуживания всего {:.0f} мес.",
    "monthly_fee": "ежемесячный платеж {:.0f} ₽",
}

# Персональное удерживающее предложение по главному фактору риска.
OFFERS = {
    "speed_complaints_30d": "бесплатный апгрейд скорости со 100 до 200 Мбит/с на 2 месяца",
    "wink_activity_change": "промокод на 1 месяц премиум-подписки Wink",
    "competitor_offer": "персональная скидка 15% на пакет «Интернет+ТВ» на 6 месяцев",
    "negative_calls_30d": "звонок персонального менеджера второй линии поддержки",
    "debt_rub": "рассрочка погашения задолженности без пени",
    "late_payments_6m": "подключение автоплатежа с бонусом 200 ₽",
}
DEFAULT_OFFER = "звонок менеджера по удержанию"


def make_dataset(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Генерирует синтетические профили абонентов с меткой оттока.

    Реальные данные (биллинг, CRM, Wink, контакт-центр) конфиденциальны,
    поэтому зависимости между признаками и оттоком заданы вручную.

    Args:
        n: число абонентов.
        seed: зерно генератора случайных чисел.

    Returns:
        DataFrame с признаками и столбцом ``churn`` (1 = ушел за 30 дней).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "region": rng.choice(REGIONS, n),
        "tariff": rng.choice(TARIFFS, n, p=[0.5, 0.35, 0.15]),
        "tenure_months": rng.integers(1, 120, n),
        "monthly_fee": rng.normal(750, 200, n).clip(300, 2500).round(),
        "has_tv": rng.random(n) < 0.6,
        "has_mobile": rng.random(n) < 0.3,
        "debt_rub": np.where(rng.random(n) < 0.15, rng.exponential(1500, n), 0).round(),
        "late_payments_6m": rng.poisson(0.5, n),
        "wink_activity_change": rng.normal(0, 30, n).clip(-100, 100).round(),
        "support_calls_30d": rng.poisson(0.8, n),
        "speed_complaints_30d": rng.poisson(0.3, n),
        "competitor_offer": rng.random(n) < 0.2,
    })
    df["negative_calls_30d"] = rng.binomial(df["support_calls_30d"], 0.4)

    logit = (
        -4.5
        + 1.6 * df["speed_complaints_30d"]
        + 1.4 * df["negative_calls_30d"]
        - 0.06 * df["wink_activity_change"]
        + 2.2 * df["competitor_offer"]
        + 0.0005 * df["debt_rub"]
        + 0.7 * df["late_payments_6m"]
        - 0.03 * df["tenure_months"]
        + 0.003 * (df["monthly_fee"] - 750)
        - 1.0 * df["has_mobile"]
        - 0.6 * df["has_tv"]
        + 0.8 * (df["region"] == "Центр")  # максимальная конкуренция
    )
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def train(df: pd.DataFrame, seed: int = 42) -> tuple[CatBoostClassifier, dict]:
    """Обучает CatBoost и считает метрики на отложенной выборке (25%).

    Returns:
        Модель и словарь метрик: AUC-ROC, precision/recall для группы
        высокого риска (вероятность выше ``HIGH_RISK``) и ее доля.
    """
    X, y = df.drop(columns="churn"), df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    model = CatBoostClassifier(
        iterations=400, depth=6, learning_rate=0.05, cat_features=CAT_FEATURES,
        random_seed=seed, verbose=False, allow_writing_files=False,
    )
    model.fit(X_tr, y_tr, eval_set=(X_te, y_te))
    proba = model.predict_proba(X_te)[:, 1]
    risk = proba > HIGH_RISK
    metrics = {
        "auc_roc": roc_auc_score(y_te, proba),
        "precision_high_risk": precision_score(y_te, risk, zero_division=0),
        "recall_high_risk": recall_score(y_te, risk),
        "high_risk_share": risk.mean(),
    }
    return model, metrics


def explain(model: CatBoostClassifier, clients: pd.DataFrame, top: int = 3) -> list[str]:
    """Текстовое обоснование прогноза для каждого клиента (SHAP).

    Args:
        model: обученная модель.
        clients: признаки клиентов (без ``churn``), индекс = ID абонента.
        top: сколько факторов риска показать.

    Returns:
        Список текстов для карточки клиента в CRM.
    """
    X = clients[model.feature_names_]
    proba = model.predict_proba(X)[:, 1]
    shap = model.get_feature_importance(Pool(X, cat_features=CAT_FEATURES), type="ShapValues")[:, :-1]
    texts = []
    for (client_id, row), p, contrib in zip(X.iterrows(), proba, shap):
        order = [i for i in np.argsort(-contrib) if contrib[i] > 0 and X.columns[i] in FACTOR_TEXT][:top]
        factors = [FACTOR_TEXT[X.columns[i]].format(float(row.iloc[i])) for i in order]
        offer = OFFERS.get(X.columns[order[0]], DEFAULT_OFFER) if order else DEFAULT_OFFER
        lines = [f"Абонент ID {client_id} ({row['region']}) с вероятностью {p:.0%} может расторгнуть договор в течение 30 дней."]
        if factors:
            lines.append("Основные факторы риска:")
            lines += [f"  {n}. {f}" for n, f in enumerate(factors, 1)]
        lines.append(f"Рекомендуемое действие: {offer}.")
        texts.append("\n".join(lines))
    return texts


if __name__ == "__main__":
    data = make_dataset()
    model, metrics = train(data)
    print("Прогноз оттока, метрики на отложенной выборке:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")
    clients = data.drop(columns="churn")
    risky = clients[model.predict_proba(clients)[:, 1] > HIGH_RISK].sample(3, random_state=0)
    print("\nКарточки клиентов из группы высокого риска:\n")
    print("\n\n".join(explain(model, risky)))
