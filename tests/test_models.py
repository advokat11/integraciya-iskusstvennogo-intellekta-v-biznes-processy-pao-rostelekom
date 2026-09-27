from src import churn, pdm, tickets


def test_churn_model_and_explanation():
    data = churn.make_dataset(n=5_000)
    model, metrics = churn.train(data)
    assert metrics["auc_roc"] > 0.85
    text = churn.explain(model, data.drop(columns="churn").head(1))[0]
    assert "с вероятностью" in text and "Рекомендуемое действие" in text


def test_pdm_model_and_plan():
    data = pdm.make_dataset(n=5_000)
    model, metrics = pdm.train(data)
    assert metrics["auc_roc"] > 0.85
    plan = pdm.maintenance_plan(model, data.drop(columns="failure_72h"))
    assert (plan["failure_proba"] > pdm.ALERT).all()
    assert plan["failure_proba"].is_monotonic_decreasing


def test_tickets_classification_and_routing():
    models, metrics = tickets.train(*tickets.make_dataset(n=2_000))
    assert metrics["intent_accuracy"] > 0.9
    assert metrics["sentiment_accuracy"] > 0.9
    urgent = tickets.route(models, "Уже сутки нет интернета! Безобразие!")
    assert urgent["queue"] == "2-я линия, вне очереди" and urgent["urgency"] == 5
    bot = tickets.route(models, "Подскажите, как настроить роутер?")
    assert bot["queue"] == "бот" and bot["answer"]
