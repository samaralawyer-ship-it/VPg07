"""Тесты агента: промпт с документами, памятью и запуск с заглушкой."""

from types import SimpleNamespace

import agent


def test_prompt_mentions_tools():
    for name in ("get_cat_fact", "get_weather", "get_dog_photo"):
        assert name in agent.SYSTEM_PROMPT


def test_prompt_includes_documents():
    docs = [SimpleNamespace(content="Турция в июле жарко.", meta={"filename": "guide.pdf"})]
    prompt = agent.build_system_prompt(documents=docs)
    assert "Фрагменты документов:" in prompt
    assert "[1] guide.pdf: Турция в июле жарко." in prompt


def test_prompt_includes_memory():
    prompt = agent.build_system_prompt(memories=[{"text": "Я люблю кошек", "score": 0.9}])
    assert "Что пользователь рассказывал ранее:" in prompt
    assert "Я люблю кошек" in prompt


class FakeAgent:
    def __init__(self, answer="Ответ агента.", system_prompt=None, calls=None):
        self.answer = answer
        self.calls = calls if calls is not None else []
        self.system_prompt = system_prompt

    def clone(self, system_prompt=None):
        return FakeAgent(self.answer, system_prompt=system_prompt, calls=self.calls)

    def run(self, messages):
        self.calls.append(messages)
        return {
            "messages": [SimpleNamespace(text=self.answer)],
            "last_message": SimpleNamespace(text=self.answer),
            "tool_call_counts": {"get_weather": 1},
            "step_count": 2,
            "exit_reason": "text",
        }


def test_run_agent_with_documents():
    fake = FakeAgent("В Турции жарко [1].")
    docs = [SimpleNamespace(content="Турция в июле жарко.", meta={"filename": "guide.pdf"})]
    result = agent.run_agent("Когда ехать?", memories=[], documents=docs, agent=fake)
    assert result["answer"] == "В Турции жарко [1]."
    assert result["tool_calls"] == {"get_weather": 1}
    assert fake.calls[0][0].text == "Когда ехать?"


def test_summarize_fallback_on_network_error(monkeypatch):
    import httpx

    def broken(*args, **kwargs):
        raise httpx.ConnectTimeout("нет связи")

    monkeypatch.setattr(agent.httpx, "post", broken)
    text = agent.summarize_document("guide.pdf", "Турция в июле")
    assert "guide.pdf" in text
    assert "загружен" in text