"""Классификация и маршрутизация обращений клиентов в поддержку (NLP).

Для текста из чата или расшифровки звонка модель определяет интент и тональность,
затем по правилам вычисляет срочность (1-5) и очередь: бот с шаблонным ответом,
первая линия или вторая линия вне очереди (нет услуги + негатив).

Модель - TF-IDF по символьным n-граммам + логистическая регрессия: обучается
за секунды без GPU и устойчива к падежам и опечаткам. Это базовая модель,
для промышленной эксплуатации в отчете предполагается дообученный ruBERT.

Запуск: ``python -m src.tickets``
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

INTENTS = {
    "нет_интернета": [
        "нет интернета", "пропал интернет", "интернет не работает", "не могу выйти в интернет",
        "роутер пишет нет подключения", "нет соединения с сетью",
    ],
    "низкая_скорость": [
        "очень низкая скорость", "интернет тормозит", "скорость меньше чем по тарифу",
        "вечером падает скорость", "страницы долго грузятся", "видео постоянно зависает из-за скорости",
    ],
    "проблема_тв": [
        "не показывает телевидение", "Wink не запускается", "пропали каналы",
        "приставка не загружается", "в Wink ошибка воспроизведения", "не работает интерактивное ТВ",
    ],
    "вопрос_по_счету": [
        "вопрос по счету", "какой у меня баланс", "почему списали деньги",
        "не прошел платеж", "пришел слишком большой счет", "как оплатить услуги",
    ],
    "смена_тарифа": [
        "хочу сменить тариф", "какие есть тарифы", "перейти на тариф подешевле",
        "подключить тариф побыстрее", "как поменять тарифный план", "хочу добавить ТВ к тарифу",
    ],
    "настройка_роутера": [
        "как настроить роутер", "как поменять пароль от Wi-Fi", "как подключить новый роутер",
        "не могу зайти в настройки роутера", "как настроить вайфай", "нужна инструкция по роутеру",
    ],
}

SENTIMENT_MARKERS = {
    "негатив": ["Безобразие!", "Сколько можно?!", "Это уже третий раз!", "Ужасный сервис.",
                "Буду жаловаться!", "Верните деньги!", "Я в ярости."],
    "нейтрально": ["", "Подскажите, пожалуйста.", "Жду ответа.", "Номер договора в профиле."],
    "позитив": ["Спасибо заранее!", "Вы всегда быстро помогаете, спасибо.", "Хорошего дня!",
                "Очень доволен вашим сервисом."],
}
GREETINGS = ["", "Здравствуйте.", "Добрый день!", "Алло,", "Привет,"]
DETAILS = ["", "уже второй день", "с утра", "со вчерашнего вечера", "после оплаты", "дома"]

# Базовая срочность интента (1-5), +1 при негативе.
URGENCY = {"нет_интернета": 4, "низкая_скорость": 3, "проблема_тв": 3,
           "вопрос_по_счету": 2, "смена_тарифа": 1, "настройка_роутера": 1}

# Шаблонные ответы бота для типовых запросов.
BOT_ANSWERS = {
    "вопрос_по_счету": "Баланс и детализация счета доступны в личном кабинете lk.rt.ru в разделе «Платежи».",
    "смена_тарифа": "Сменить тариф можно в личном кабинете в разделе «Услуги» - изменения вступят в силу сразу.",
    "настройка_роутера": "Инструкция по настройке роутера и смене пароля Wi-Fi: rt.ru/help/router.",
}


def make_dataset(n: int = 6_000, seed: int = 1) -> tuple[list[str], list[str], list[str]]:
    """Генерирует синтетические обращения из шаблонов.

    Returns:
        Тексты, интенты и тональности.
    """
    rng = np.random.default_rng(seed)
    texts, intents, sentiments = [], [], []
    for _ in range(n):
        intent = rng.choice(list(INTENTS))
        sentiment = rng.choice(list(SENTIMENT_MARKERS), p=[0.4, 0.45, 0.15])
        parts = [rng.choice(GREETINGS), rng.choice(INTENTS[intent]), rng.choice(DETAILS),
                 rng.choice(SENTIMENT_MARKERS[sentiment])]
        texts.append(" ".join(p for p in parts if p))
        intents.append(intent)
        sentiments.append(sentiment)
    return texts, intents, sentiments


def _model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True, sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=5),
    )


def train(texts, intents, sentiments, seed: int = 1) -> tuple[dict, dict]:
    """Обучает классификаторы интента и тональности (отложенная выборка 25%).

    Returns:
        Модели ``{"intent": ..., "sentiment": ...}`` и метрики: accuracy и
        macro-F1 по интентам, accuracy по тональности.
    """
    split = train_test_split(texts, intents, sentiments, test_size=0.25, random_state=seed, stratify=intents)
    X_tr, X_te, i_tr, i_te, s_tr, s_te = split
    models = {"intent": _model().fit(X_tr, i_tr), "sentiment": _model().fit(X_tr, s_tr)}
    i_pred = models["intent"].predict(X_te)
    metrics = {
        "intent_accuracy": accuracy_score(i_te, i_pred),
        "intent_f1_macro": f1_score(i_te, i_pred, average="macro"),
        "sentiment_accuracy": accuracy_score(s_te, models["sentiment"].predict(X_te)),
    }
    return models, metrics


def route(models: dict, text: str) -> dict:
    """Определяет интент, тональность, срочность и очередь для обращения."""
    intent = models["intent"].predict([text])[0]
    sentiment = models["sentiment"].predict([text])[0]
    urgency = min(URGENCY[intent] + (sentiment == "негатив"), 5)
    if intent == "нет_интернета" and sentiment == "негатив":
        queue, answer = "2-я линия, вне очереди", None
    elif intent in BOT_ANSWERS and sentiment != "негатив":
        queue, answer = "бот", BOT_ANSWERS[intent]
    else:
        queue, answer = "1-я линия", None
    return {"intent": intent, "sentiment": sentiment, "urgency": urgency, "queue": queue, "answer": answer}


if __name__ == "__main__":
    models, metrics = train(*make_dataset())
    print("Классификатор обращений, метрики на отложенной выборке:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")
    print("\nПримеры маршрутизации:")
    for msg in [
        "Добрый день! Уже сутки нет интернета дома. Сколько можно?!",
        "Подскажите, как поменять пароль от вайфая? Спасибо заранее!",
        "Wink опять не запускается на приставке, ужасный сервис.",
        "Почему с меня списали деньги два раза?",
    ]:
        r = route(models, msg)
        print(f"\n> {msg}\n  {r['intent']} | {r['sentiment']} | срочность {r['urgency']} | {r['queue']}")
        if r["answer"]:
            print(f"  Ответ бота: {r['answer']}")
