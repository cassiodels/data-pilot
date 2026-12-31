"""Testes do agente de Function Calling e paridade Painel == Chat."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from src.llm import (
    MAX_TOOL_ROUNDS,
    LLMConfig,
    LLMConfigurationError,
    execute_tool,
    resolve_llm_config,
    run_agent,
)
from src.metrics import (
    average_revenue_per_client,
    cancellation_rate,
    metrics_by_period,
    monthly_revenue,
    revenue_by_channel,
    sales_summary,
    top_cities_by_revenue,
)
from src.preprocess import CLEAN_PATH, load_clean_sales, preprocess_sales


def _load_project_df():
    if not CLEAN_PATH.exists():
        preprocess_sales()
    return load_clean_sales(CLEAN_PATH)


def test_resolve_llm_config_providers() -> None:
    cfg_or = resolve_llm_config({"OPENROUTER_API_KEY": "sk-or-test-key"})
    assert cfg_or.provider == "openrouter"
    assert cfg_or.model == "openrouter/free"

    cfg_gemini = resolve_llm_config({"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "gem-test-key"})
    assert cfg_gemini.provider == "gemini"
    assert cfg_gemini.model == "gemini-3.5-flash-lite"

    cfg_groq = resolve_llm_config({"LLM_PROVIDER": "groq", "GROQ_API_KEY": "gsk-test-key"})
    assert cfg_groq.provider == "groq"
    assert cfg_groq.model == "llama-3.3-70b-versatile"

    with pytest.raises(LLMConfigurationError):
        resolve_llm_config({"OPENROUTER_API_KEY": "sua_chave_openrouter_aqui"})

    with pytest.raises(LLMConfigurationError):
        resolve_llm_config({"LLM_PROVIDER": "unknown", "OPENROUTER_API_KEY": "sk-test"})


def test_panel_and_chat_tool_parity() -> None:
    df = _load_project_df()

    summary_tool = execute_tool("sales_summary", {}, df)
    summary_panel = sales_summary(df)
    assert summary_tool["receita_total"] == summary_panel["receita_total"]
    assert summary_tool["total_pedidos"] == summary_panel["total_pedidos"]
    assert summary_tool["receita_media_por_cliente"] == summary_panel["receita_media_por_cliente"]

    monthly_tool = execute_tool("monthly_revenue", {}, df)
    assert monthly_tool["meses"] == monthly_revenue(df).to_dict(orient="records")

    cancel_tool = execute_tool("cancellation_rate", {}, df)
    assert cancel_tool["taxa_cancelamento_pct"] == cancellation_rate(df)

    arpu_tool = execute_tool("average_revenue_per_client", {}, df)
    assert arpu_tool["receita_media_por_cliente"] == average_revenue_per_client(df)

    cities_tool = execute_tool("top_cities", {"limit": 5}, df)
    assert cities_tool["cidades"] == top_cities_by_revenue(df, limit=5).to_dict(orient="records")

    channels_tool = execute_tool("revenue_by_channel", {}, df)
    assert channels_tool["canais"] == revenue_by_channel(df).to_dict(orient="records")

    period_tool = execute_tool(
        "metrics_by_period",
        {"start_date": "2025-01-01", "end_date": "2025-06-30", "category": "Eletrônicos"},
        df,
    )
    period_panel = metrics_by_period(
        df, start_date="2025-01-01", end_date="2025-06-30", category="Eletrônicos"
    )
    assert period_tool["receita_total"] == period_panel["receita_total"]
    assert period_tool["total_pedidos"] == period_panel["total_pedidos"]


def test_execute_tool_edge_cases() -> None:
    df = _load_project_df()
    assert "error" in execute_tool("inexistente", {}, df)
    assert "error" in execute_tool("sales_summary", {"category": "Inexistente"}, df)
    assert "error" in execute_tool("top_cities", {"limit": 99}, df)
    assert "error" in execute_tool("metrics_by_period", {"start_date": "2025-01-01"}, df)
    assert "error" in execute_tool(
        "metrics_by_period", {"start_date": "2025-09-01", "end_date": "2025-01-01"}, df
    )


class _FakeMessage:
    def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role}
        if self.content is not None or not exclude_none:
            payload["content"] = self.content
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        return payload


def _make_tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> Any:
    raw_args = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=raw_args))


class _FakeClient:
    def __init__(self, responses: list[_FakeMessage]):
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.calls: list[dict[str, Any]] = []

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        msg = self._responses.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_run_agent_multi_round_tool_calling() -> None:
    df = _load_project_df()
    fake_client = _FakeClient(
        [
            _FakeMessage(
                tool_calls=[
                    _make_tool_call("call_1", "sales_summary", {}),
                    _make_tool_call(
                        "call_2", "top_cities", {"limit": 5, "category": "Eletrônicos"}
                    ),
                ]
            ),
            _FakeMessage(
                tool_calls=[
                    _make_tool_call("call_3", "sales_summary", "{json-invalido"),
                ]
            ),
            _FakeMessage(content="Análise concluída com base nos dados calculados."),
        ]
    )
    cfg = LLMConfig(
        provider="openrouter",
        model="openrouter/free",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
        extra_headers={},
    )

    result = run_agent(
        question="Me dê um resumo geral e o top 5 cidades em Eletrônicos.",
        df=df,
        client=fake_client,
        config=cfg,
    )
    assert result.answer == "Análise concluída com base nos dados calculados."
    assert len(result.tool_traces) == 3
    assert result.tool_traces[0].tool_name == "sales_summary"
    assert result.tool_traces[1].tool_name == "top_cities"
    assert "error" in result.tool_traces[2].result


def test_run_agent_respects_max_tool_rounds() -> None:
    df = _load_project_df()
    loop_messages = [
        _FakeMessage(tool_calls=[_make_tool_call(f"c{i}", "sales_summary", {})])
        for i in range(MAX_TOOL_ROUNDS)
    ]
    fake_client = _FakeClient(loop_messages)
    cfg = LLMConfig(
        provider="openrouter",
        model="openrouter/free",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
        extra_headers={},
    )

    result = run_agent("Teste limite", df=df, client=fake_client, config=cfg)
    assert len(result.tool_traces) == MAX_TOOL_ROUNDS
    assert "limite máximo" in result.answer
