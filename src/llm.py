"""Agente de Function Calling em Python puro (sem framework de agentes).

Suporta provedores compatíveis com a API de Chat Completions da OpenAI:
- openrouter (padrão do desafio): openrouter/free
- gemini (Google AI Studio): gemini-3.5-flash-lite
- groq: llama-3.3-70b-versatile
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from src.metrics import (
    average_revenue_per_client,
    cancellation_rate,
    filter_by_category,
    metrics_by_period,
    monthly_revenue,
    revenue_by_channel,
    sales_summary,
    top_cities_by_revenue,
    unique_clients,
)

MAX_TOOL_ROUNDS = 5
MAX_RETRIES = 2
MAX_HISTORY_MESSAGES = 6

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
        "default_model": "openrouter/free",
        "label": "OpenRouter",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash-lite",
        "label": "Google AI Studio (Gemini)",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile",
        "label": "Groq",
    },
}

SYSTEM_PROMPT = (
    "Você é o Data Pilot, um analista de dados de vendas sênior que responde em português.\n"
    "Regra absoluta: O Python calcula, você só explica.\n"
    "- NUNCA invente, estime ou arredonde números sem antes consultar as ferramentas disponíveis.\n"
    "- Sempre chame a ferramenta mais adequada (ou mais de uma, se a pergunta comparar períodos, "
    "categorias ou métricas diferentes).\n"
    "- Formate valores monetários no padrão brasileiro (ex.: R$ 1.234,56) e percentuais com "
    "vírgula (ex.: 18,4%).\n"
    "- Seja objetivo, claro e destaque insights acionáveis baseados exclusivamente nos dados "
    "retornados pelas ferramentas.\n"
    "- Se alguma ferramenta retornar erro, explique o motivo de forma amigável e indique os "
    "parâmetros válidos."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sales_summary",
            "description": (
                "Retorna os principais KPIs consolidados de vendas (receita total, pedidos "
                "concluídos, produtos vendidos, clientes únicos, ticket médio, receita média por "
                "cliente e taxa de cancelamento). Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": (
                            "Categoria opcional para filtrar (ex.: Eletrônicos, Móveis, "
                            "Acessórios, Casa Inteligente, Utilidades)."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "monthly_revenue",
            "description": (
                "Retorna a série histórica de receita e quantidade de pedidos concluídos "
                "agrupada por mês (AAAA-MM). Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar os dados mensais.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancellation_rate",
            "description": (
                "Retorna a taxa de cancelamento dos pedidos em percentual (%), além da contagem "
                "de pedidos totais e cancelados. Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "average_revenue_per_client",
            "description": (
                "Retorna a receita média por cliente único considerando apenas pedidos concluídos "
                "e a quantidade de clientes únicos. Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_cities",
            "description": (
                "Retorna o ranking das cidades que mais geram receita em pedidos concluídos, "
                "com receita, pedidos e participação percentual."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": (
                            "Quantidade de cidades no ranking (padrão: 5, mín: 1, máx: 20)."
                        ),
                    },
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar o ranking.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revenue_by_channel",
            "description": (
                "Retorna receita, quantidade de pedidos, ticket médio e participação percentual "
                "por canal de venda (site, marketplace, aplicativo, loja física)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "metrics_by_period",
            "description": (
                "Calcula os principais indicadores de vendas para um intervalo específico de datas "
                "(ex.: comparar 1º semestre vs 2º semestre ou um mês específico). "
                "Use sempre o formato AAAA-MM-DD."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Data inicial inclusiva no formato AAAA-MM-DD.",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Data final inclusiva no formato AAAA-MM-DD.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Categoria opcional para filtrar dentro do período.",
                    },
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
]


class LLMConfigurationError(RuntimeError):
    """Erro disparado quando o provedor ou a chave de API não estão configurados."""


class LLMServiceError(RuntimeError):
    """Erro amigável disparado quando a chamada ao provedor de LLM falha."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str
    base_url: str
    extra_headers: dict[str, str]


@dataclass(frozen=True)
class ToolExecutionTrace:
    round_number: int
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_ms: float


@dataclass(frozen=True)
class AgentResponse:
    answer: str
    tool_traces: list[ToolExecutionTrace]
    provider: str
    model: str
    total_duration_ms: float


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value.quantize(Decimal("0.01")))
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"Tipo não serializável em JSON: {type(value).__name__}")


def _is_placeholder_key(api_key: str) -> bool:
    cleaned = api_key.strip().lower()
    return (
        not cleaned
        or cleaned.startswith("sua_chave")
        or cleaned.startswith("your_")
        or cleaned in {"sk-...", "changeme"}
    )


def resolve_llm_config(env: Mapping[str, str] | None = None) -> LLMConfig:
    """Resolve provedor, modelo, base_url e API key a partir das variáveis de ambiente."""
    if env is None:
        load_dotenv()
        source: Mapping[str, str] = os.environ
    else:
        source = env

    provider = (source.get("LLM_PROVIDER") or "openrouter").strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        supported = ", ".join(PROVIDER_DEFAULTS.keys())
        raise LLMConfigurationError(
            f"Provedor LLM inválido: '{provider}'. Valores suportados: {supported}."
        )

    spec = PROVIDER_DEFAULTS[provider]
    api_key = (source.get(spec["api_key_env"]) or "").strip()
    if _is_placeholder_key(api_key):
        raise LLMConfigurationError(
            f"Chave de API não configurada para {spec['label']}. "
            f"Copie `.env.example` para `.env` e defina `{spec['api_key_env']}`."
        )

    model = (source.get(spec["model_env"]) or spec["default_model"]).strip()
    extra_headers: dict[str, str] = {}
    if provider == "openrouter":
        extra_headers["X-Title"] = "Data Pilot"

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=spec["base_url"],
        extra_headers=extra_headers,
    )


def get_configured_provider_status(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Retorna o status atual de configuração do provedor LLM sem lançar exceções."""
    try:
        config = resolve_llm_config(env=env)
        return {
            "ready": True,
            "provider": config.provider,
            "provider_label": PROVIDER_DEFAULTS[config.provider]["label"],
            "model": config.model,
            "error": None,
        }
    except LLMConfigurationError as exc:
        source: Mapping[str, str] = os.environ if env is None else env
        raw_provider = (source.get("LLM_PROVIDER") or "openrouter").strip().lower()
        spec = PROVIDER_DEFAULTS.get(raw_provider, PROVIDER_DEFAULTS["openrouter"])
        return {
            "ready": False,
            "provider": raw_provider,
            "provider_label": spec["label"],
            "model": (source.get(spec["model_env"]) or spec["default_model"]).strip(),
            "error": str(exc),
        }


def _validate_category(df: pd.DataFrame, category: str | None) -> tuple[pd.DataFrame, str | None]:
    """Valida e filtra categoria opcional, retornando erro legível se inexistente."""
    if category is None or not str(category).strip():
        return df.copy(), None

    requested = str(category).strip()
    available = sorted(df["categoria"].dropna().astype(str).unique().tolist())
    filtered = filter_by_category(df, requested)
    if filtered.empty:
        return (
            filtered,
            f"Categoria '{requested}' não encontrada no escopo atual. "
            f"Categorias disponíveis: {', '.join(available)}.",
        )
    return filtered, None


def execute_tool(
    name: str,
    arguments: dict[str, Any] | None,
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Executa uma ferramenta Python pelo nome e retorna um dicionário serializável."""
    args = arguments or {}
    category = args.get("category")

    if name == "sales_summary":
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        return {
            "categoria": str(category).strip() if category else "todas",
            **sales_summary(scoped_df),
        }

    if name == "monthly_revenue":
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        data = monthly_revenue(scoped_df).to_dict(orient="records")
        return {
            "categoria": str(category).strip() if category else "todas",
            "meses": data,
        }

    if name == "cancellation_rate":
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        total = int(scoped_df["pedido_id"].nunique())
        cancelled = int(scoped_df.loc[scoped_df["status"] == "cancelado", "pedido_id"].nunique())
        return {
            "categoria": str(category).strip() if category else "todas",
            "taxa_cancelamento_pct": cancellation_rate(scoped_df),
            "pedidos_cancelados": cancelled,
            "pedidos_totais": total,
        }

    if name == "average_revenue_per_client":
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        return {
            "categoria": str(category).strip() if category else "todas",
            "receita_media_por_cliente": average_revenue_per_client(scoped_df),
            "clientes_unicos": unique_clients(scoped_df),
        }

    if name == "top_cities":
        raw_limit = args.get("limit", 5)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            return {"error": f"Parâmetro 'limit' inválido: '{raw_limit}'. Informe um inteiro."}
        if not 1 <= limit <= 20:
            return {"error": "O parâmetro 'limit' deve estar entre 1 e 20."}

        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        records = top_cities_by_revenue(scoped_df, limit=limit).to_dict(orient="records")
        return {
            "categoria": str(category).strip() if category else "todas",
            "limite": limit,
            "cidades": records,
        }

    if name == "revenue_by_channel":
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        records = revenue_by_channel(scoped_df).to_dict(orient="records")
        return {
            "categoria": str(category).strip() if category else "todas",
            "canais": records,
        }

    if name == "metrics_by_period":
        start_date = args.get("start_date")
        end_date = args.get("end_date")
        if not start_date or not end_date:
            return {
                "error": "Os parâmetros 'start_date' e 'end_date' (AAAA-MM-DD) são obrigatórios."
            }
        scoped_df, err = _validate_category(df, category)
        if err:
            return {"error": err}
        try:
            return metrics_by_period(
                scoped_df,
                start_date=str(start_date),
                end_date=str(end_date),
                category=str(category).strip() if category else None,
            )
        except ValueError as exc:
            return {"error": str(exc)}

    return {"error": f"Ferramenta desconhecida: {name}"}


def _call_with_retries(client: Any, config: LLMConfig, messages: list[dict[str, Any]]) -> Any:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(
                model=config.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.1,
            )
        except AuthenticationError as exc:
            label = PROVIDER_DEFAULTS[config.provider]["label"]
            raise LLMServiceError(
                f"Falha de autenticação no {label}. Verifique se sua chave de API no `.env` está "
                "correta e ativa."
            ) from exc
        except BadRequestError as exc:
            message = str(exc)
            lower_msg = message.lower()
            if "tool" in lower_msg or "function" in lower_msg:
                raise LLMServiceError(
                    f"O modelo '{config.model}' não suporta chamada de ferramentas (tool calling) "
                    "neste provedor. Troque para um modelo compatível no `.env` (ex.: "
                    "`gemini-3.5-flash-lite` ou um modelo OpenRouter com suporte a tools)."
                ) from exc
            raise LLMServiceError(
                f"Requisição inválida enviada ao modelo '{config.model}': {message}"
            ) from exc
        except (RateLimitError, APIConnectionError, InternalServerError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(0.8 * (attempt + 1))
                continue
        except APIError as exc:
            raise LLMServiceError(
                f"Erro na API do provedor {PROVIDER_DEFAULTS[config.provider]['label']}: {exc}"
            ) from exc

    if isinstance(last_error, RateLimitError):
        raise LLMServiceError(
            "Limite temporário de requisições atingido no provedor (rate limit). "
            "Modelos gratuitos oscilam com frequência — aguarde alguns segundos e tente novamente."
        ) from last_error

    raise LLMServiceError(
        "Não foi possível conectar ao provedor de IA após múltiplas tentativas. "
        "Verifique sua conexão e tente novamente."
    ) from last_error


def _normalize_message_dict(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    if isinstance(message, dict):
        return dict(message)
    return {
        "role": getattr(message, "role", "assistant"),
        "content": getattr(message, "content", None),
    }


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "\n".join(part for part in parts if part).strip()
    return ""


def run_agent(
    question: str,
    df: pd.DataFrame,
    history: list[dict[str, str]] | None = None,
    client: Any | None = None,
    config: LLMConfig | None = None,
) -> AgentResponse:
    """Executa o loop agêntico de tool calling (máx. MAX_TOOL_ROUNDS rodadas)."""
    started_at = time.perf_counter()
    resolved_config = config or resolve_llm_config()
    llm_client = client or OpenAI(
        api_key=resolved_config.api_key,
        base_url=resolved_config.base_url,
        default_headers=resolved_config.extra_headers or None,
    )

    available_categories = sorted(df["categoria"].dropna().astype(str).unique().tolist())
    context_note = f"Categorias disponíveis no escopo atual: {', '.join(available_categories)}."

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{context_note}"}
    ]
    if history:
        recent = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in history[-MAX_HISTORY_MESSAGES:]
            if msg.get("role") in {"user", "assistant"} and msg.get("content")
        ]
        messages.extend(recent)
    messages.append({"role": "user", "content": question})

    traces: list[ToolExecutionTrace] = []

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        response = _call_with_retries(llm_client, resolved_config, messages)
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMServiceError("O provedor retornou uma resposta vazia.")

        message = choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []

        if not tool_calls:
            answer = _extract_content_text(getattr(message, "content", None))
            if not answer:
                answer = (
                    "Recebi os dados, mas o modelo retornou uma resposta vazia. Tente reformular "
                    "a pergunta ou tentar novamente."
                )
            total_ms = (time.perf_counter() - started_at) * 1000
            return AgentResponse(
                answer=answer,
                tool_traces=traces,
                provider=resolved_config.provider,
                model=resolved_config.model,
                total_duration_ms=round(total_ms, 1),
            )

        messages.append(_normalize_message_dict(message))

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            raw_args = tool_call.function.arguments or "{}"
            tool_started = time.perf_counter()
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("Os argumentos da ferramenta devem ser um objeto JSON.")
                result = execute_tool(tool_name, parsed_args, df)
            except (json.JSONDecodeError, ValueError) as exc:
                parsed_args = {"raw_arguments": raw_args}
                result = {"error": f"Argumentos inválidos em JSON: {exc}"}

            duration_ms = round((time.perf_counter() - tool_started) * 1000, 2)
            # Serializa via JSON com _json_default para garantir consistência no trace e no retorno
            serialized_result = json.dumps(result, ensure_ascii=False, default=_json_default)
            normalized_result = json.loads(serialized_result)

            traces.append(
                ToolExecutionTrace(
                    round_number=round_number,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    result=normalized_result,
                    duration_ms=duration_ms,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": serialized_result,
                }
            )

    total_ms = (time.perf_counter() - started_at) * 1000
    return AgentResponse(
        answer=(
            "Não foi possível concluir a análise dentro do limite máximo de consultas às "
            f"ferramentas ({MAX_TOOL_ROUNDS} rodadas). "
            "Tente dividir sua pergunta em partes menores."
        ),
        tool_traces=traces,
        provider=resolved_config.provider,
        model=resolved_config.model,
        total_duration_ms=round(total_ms, 1),
    )
