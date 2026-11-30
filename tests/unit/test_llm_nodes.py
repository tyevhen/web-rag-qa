from typing import Any, TypedDict, cast

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import START, StateGraph

from agent.config import TopicConfig
from agent.nodes import _llm, reasoner
from agent.nodes.augmenter import make_augmenter
from agent.state import AgentState, Chunk, initial_state


def _state(**overrides: Any) -> AgentState:
    return cast(AgentState, {**initial_state("q", []), **overrides})


def test_parse_lines_strips_list_markers_and_blanks():
    content = "\n1. What is A?\n2) What is B?\n\n- dash item\n* star item\n• bullet\n  plain  \n"

    assert _llm.parse_lines(content) == ["What is A?", "What is B?", "dash item", "star item", "bullet", "plain"]


def test_parse_lines_keeps_numbers_inside_text():
    assert _llm.parse_lines("2024 budget\n3.5 percent rate") == ["2024 budget", "3.5 percent rate"]


@pytest.mark.parametrize(("response", "expected"), [
    ("1. a plain\n2. b plain", ["a", "b", "a plain", "b plain"]),  # originals first, then rewrites
    ("a\nb plain", ["a", "b", "b plain"]),                         # unchanged rewrite is not duplicated
    ("only one line", ["a", "b"]),                                  # wrong count: originals only
])
async def test_augmenter(monkeypatch, response: str, expected: list[str]):
    monkeypatch.setattr(_llm, "get_llm", lambda: FakeListChatModel(responses=[response]))

    result = await make_augmenter()(_state(sub_questions=["a", "b"]))

    assert result["sub_questions"] == expected


async def test_reasoner_numbers_context_in_graded_order_and_maps_history(monkeypatch):
    sent: dict[str, Any] = {}

    async def record(prompt, **kwargs):
        sent["messages"] = prompt.format_messages(**kwargs)
        return " answer [1] "

    monkeypatch.setattr(reasoner, "invoke_chain", record)
    chunks = [Chunk(content=t, metadata={}, id=t, score=0.0) for t in ("first", "second")]
    history = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}, {"role": "assistant", "content": "hello"}]

    result = await reasoner.make_reasoner(TopicConfig(system_prompt="persona"))(_state(graded_chunks=chunks, history=history))

    system, user_turn, ai_turn, question = sent["messages"]
    assert result == {"answer": "answer [1]"}
    assert isinstance(system, SystemMessage) and system.content == "persona"
    assert isinstance(user_turn, HumanMessage) and user_turn.content == "hi"  # unknown "tool" role dropped
    assert isinstance(ai_turn, AIMessage) and ai_turn.content == "hello"
    assert "[1] first\n\n---\n\n[2] second" in str(question.content)


async def test_reasoner_rewrites_full_width_citations(monkeypatch):
    async def fake(prompt, **kwargs):
        return "Warm it【1】. Do not rub【2†L9-L12】."

    monkeypatch.setattr(reasoner, "invoke_chain", fake)
    chunks = [Chunk(content=t, metadata={}, id=t, score=0.0) for t in ("a", "b")]

    result = await reasoner.make_reasoner(TopicConfig(system_prompt="p"))(_state(graded_chunks=chunks))

    assert result == {"answer": "Warm it[1]. Do not rub[2]."}


def test_run_config_picks_the_model_only_for_that_run(monkeypatch):
    monkeypatch.setattr(_llm, "models", lambda: {"app-model": "http://app/v1", "other": "http://other/v1"})
    monkeypatch.setattr(_llm.get_settings(), "llm_model", "app-model")
    def pick(_: None) -> tuple[str, str | None]:
        llm = _llm.get_llm()
        return llm.model_name, llm.openai_api_base

    assert RunnableLambda(pick).invoke(None, config={"configurable": {"model": "other"}}) == ("other", "http://other/v1")
    assert _llm.get_llm().model_name == "app-model"


def test_models_lists_the_app_model_then_extra_local_ones_then_the_judge(monkeypatch):
    s = _llm.get_settings()
    for field, value in {"llm_model": "app", "llm_base_url": "http://local/v1", "llm_extra_models": ["app-ft"],
                         "eval_judge_base_url": "http://judge/v1", "eval_judge_model": "judge"}.items():
        monkeypatch.setattr(s, field, value)
    assert _llm.models() == {"app": "http://local/v1", "app-ft": "http://local/v1", "judge": "http://judge/v1"}


class _Empty(TypedDict, total=False):
    x: int


def test_run_config_picks_a_model_per_node(monkeypatch):
    monkeypatch.setattr(_llm, "models", lambda: {"app": "http://app/v1"})
    monkeypatch.setattr(_llm.get_settings(), "llm_model", "app")
    seen: dict[str, str] = {}

    def node(name: str):
        def run(state: _Empty) -> dict[str, Any]:
            seen[name] = _llm.get_llm().model_name
            return {}
        return run

    g = StateGraph(_Empty)
    g.add_node("screen", node("screen"))
    g.add_node("reason", node("reason"))
    g.add_edge(START, "screen")
    g.add_edge("screen", "reason")
    g.compile().invoke({}, {"configurable": {"model": "picked", "models": {"reason": "tuned"}}})

    assert seen == {"screen": "picked", "reason": "tuned"}
