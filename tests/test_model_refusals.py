from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_agent.config import Settings
from rag_agent.evals.runner import run_evaluation
from rag_agent.evidence import REFUSAL_ANSWER
from rag_agent.llm import ANSWER_RULES, NOT_IN_DOCUMENTS, LangChainLLMProvider
from rag_agent.schemas import RetrievedChunk


def provider(reply: str) -> tuple[LangChainLLMProvider, list]:
    seen: list = []

    def invoke(prompt, config=None):
        seen.append(prompt)
        return SimpleNamespace(
            content=reply, usage_metadata={"input_tokens": 9, "output_tokens": 2}
        )

    model = LangChainLLMProvider.__new__(LangChainLLMProvider)
    model._client = SimpleNamespace(invoke=invoke)
    model._provider = "openai"
    return model, seen


CHUNKS = [
    RetrievedChunk(
        chunk_id="1",
        document_id="1",
        source_name="pto_policy.md",
        content="15 days.",
        fused_score=1.0,
    )
]


@pytest.mark.parametrize(
    "reply",
    [NOT_IN_DOCUMENTS, f"{NOT_IN_DOCUMENTS}. It is probably 20 days. [source: pto_policy.md]"],
)
def test_a_declined_question_returns_only_the_standard_refusal(reply):
    model, seen = provider(reply)
    result = model.answer_question("How many volunteer days?", CHUNKS)
    assert result.refused and result.text == REFUSAL_ANSWER
    assert result.usage.total_tokens == 11
    assert seen[0][0] == ("system", ANSWER_RULES)


def test_a_supported_answer_is_kept():
    model, _ = provider("New hires get 15 days. [source: pto_policy.md]")
    result = model.answer_question("How many days?", CHUNKS)
    assert not result.refused and result.text.startswith("New hires get 15 days.")


def test_the_marker_does_not_affect_other_prompts():
    model, _ = provider(NOT_IN_DOCUMENTS)
    assert not model.complete("Grade this.", "Answer").refused


def test_refusals_by_the_model_count_in_the_evaluation(monkeypatch):
    model, _ = provider(NOT_IN_DOCUMENTS)
    monkeypatch.setattr("rag_agent.evals.runner.build_llm_provider", lambda settings: model)
    report = run_evaluation(
        "data/eval_datasets/refusal_tuning.yaml",
        Settings(app_env="test", jwt_secret="test-secret"),
        use_configured_llm=True,
    )
    assert report.metrics["refusal_recall"] == report.metrics["declined_any_form"] == 1.0
    assert report.metrics["false_refusal_rate"] == 1.0
