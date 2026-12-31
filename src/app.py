"""Aplicação Streamlit do Data Pilot — Painel de Vendas e Agente de IA."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.formatting import format_brl, format_delta_pct, format_int, format_pct
from src.llm import (
    LLMConfigurationError,
    LLMServiceError,
    ToolExecutionTrace,
    get_configured_provider_status,
    run_agent,
)
from src.metrics import (
    average_revenue_per_client,
    average_ticket_value,
    cancellation_rate,
    filter_by_category,
    monthly_revenue,
    monthly_revenue_mom_delta,
    products_sold,
    revenue_by_category,
    revenue_by_channel,
    top_cities_by_revenue,
    total_orders,
    total_revenue,
    unique_clients,
)
from src.preprocess import (
    CLEAN_PATH,
    RAW_PATH,
    load_clean_sales,
    load_quality_report,
    preprocess_sales,
)

MENU_DASHBOARD = "Painel de Vendas"
MENU_CHAT = "Converse com os Dados"

QUICK_PROMPTS: tuple[str, ...] = (
    "Resumo geral e receita média por cliente",
    "Compare a receita do 1º semestre vs 2º semestre de 2025",
    "Quais as 5 cidades que mais vendem em Eletrônicos?",
    "Qual canal gera mais receita e qual a taxa de cancelamento?",
)

# Paleta Dark Azul-Petróleo (Deep Slate + Teal)
TEAL_PRIMARY = "#14B8A6"
CYAN_ACCENT = "#38BDF8"
SLATE_GRID = "rgba(148, 163, 184, 0.14)"
TEXT_PRIMARY = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
TEAL_PALETTE = ["#14B8A6", "#0D9488", "#38BDF8", "#0284C7", "#2DD4BF", "#64748B"]


def _inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(17, 29, 44, 0.92), rgba(13, 23, 36, 0.92));
            border: 1px solid rgba(20, 184, 166, 0.24);
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
            min-height: 134px;
        }
        div[data-testid="stMetric"] label {
            color: #94A3B8 !important;
            font-size: 0.84rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
            line-height: 1.3 !important;
            white-space: nowrap !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.71rem !important;
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 1rem;
        }
        section[data-testid="stSidebar"] hr {
            margin: 0.65rem 0 !important;
        }
        div[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .dp-hero-subtitle {
            color: #94A3B8;
            font-size: 0.94rem;
            margin-top: -0.5rem;
            margin-bottom: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_data() -> tuple[pd.DataFrame, dict[str, Any] | None]:
    if not CLEAN_PATH.exists():
        if not RAW_PATH.exists():
            from src.generate_data import generate_sales_csv

            generate_sales_csv()
        preprocess_sales()
    return load_clean_sales(), load_quality_report()


def _apply_plotly_theme(fig: Any, height: int = 340) -> Any:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_PRIMARY, "family": "sans-serif", "size": 12},
        margin={"l": 12, "r": 32, "t": 18, "b": 16},
        xaxis={
            "gridcolor": SLATE_GRID,
            "linecolor": SLATE_GRID,
            "tickfont": {"color": TEXT_MUTED},
        },
        yaxis={
            "gridcolor": SLATE_GRID,
            "linecolor": SLATE_GRID,
            "tickfont": {"color": TEXT_MUTED},
        },
        hoverlabel={
            "bgcolor": "#0F172A",
            "bordercolor": TEAL_PRIMARY,
            "font": {"color": TEXT_PRIMARY},
        },
        legend={"font": {"color": TEXT_PRIMARY}},
    )
    return fig


def _render_sidebar(df: pd.DataFrame, provider_status: dict[str, Any]) -> tuple[str, list[str]]:
    with st.sidebar:
        st.markdown("## :material/analytics: DataPilot")
        st.caption("Inteligência de Vendas • Python calcula, IA explica")
        st.divider()

        page = st.radio(
            "Navegação",
            options=[MENU_DASHBOARD, MENU_CHAT],
            index=0,
            key="navigation_menu",
        )

        st.divider()
        st.subheader(":material/tune: Filtros")
        categories = sorted(df["categoria"].dropna().astype(str).unique().tolist())
        selected_categories = st.pills(
            "Categorias",
            options=categories,
            selection_mode="multi",
            key="selected_categories",
        )
        selected_list = list(selected_categories) if selected_categories else []
        if selected_list:
            st.caption(f"Filtrando {len(selected_list)} de {len(categories)} categorias.")
        else:
            st.caption("Exibindo todas as categorias.")

        st.divider()
        st.subheader(":material/smart_toy: Agente IA")
        if provider_status["ready"]:
            st.success(
                f"**{provider_status['provider_label']}** pronto\n\n`{provider_status['model']}`",
                icon=":material/check_circle:",
            )
        else:
            st.warning(
                f"**{provider_status['provider_label']}** sem chave no `.env`.\n\n"
                "O painel funciona offline normalmente.",
                icon=":material/key:",
            )

        st.caption(f"Base limpa: **{format_int(len(df))}** registros")

    return page, selected_list


def _render_dashboard(
    filtered_df: pd.DataFrame,
    selected_categories: list[str],
    quality_report: dict[str, Any] | None,
) -> None:
    scope_label = (
        f"Categorias: {', '.join(selected_categories)}" if selected_categories else "Base completa"
    )
    head_left, head_right = st.columns([2.9, 1.1], vertical_alignment="center")
    with head_left:
        st.title(":material/space_dashboard: Painel de Vendas", anchor=False)
        st.markdown(
            '<p class="dp-hero-subtitle">'
            "Indicadores de pedidos concluídos calculados diretamente em Python."
            "</p>",
            unsafe_allow_html=True,
        )
        st.badge(scope_label, icon=":material/filter_alt:", color="blue")
    with head_right:
        csv_bytes = filtered_df.to_csv(index=False, sep=";", decimal=",").encode("utf-8")
        st.download_button(
            label="Exportar CSV",
            data=csv_bytes,
            file_name="data_pilot_vendas_filtradas.csv",
            mime="text/csv",
            icon=":material/download:",
            use_container_width=True,
        )

    st.space("small")

    rev_total = total_revenue(filtered_df)
    orders_total = total_orders(filtered_df)
    ticket_avg = average_ticket_value(filtered_df)
    arpu = average_revenue_per_client(filtered_df)
    clients = unique_clients(filtered_df)
    items = products_sold(filtered_df)
    cancel_pct = cancellation_rate(filtered_df)
    monthly_df = monthly_revenue(filtered_df)
    mom = monthly_revenue_mom_delta(filtered_df)

    # Linha 1 — KPIs principais
    col1, col2, col3, col4 = st.columns([1.2, 1.15, 0.88, 1.0])
    col1.metric(
        "Receita Total",
        format_brl(rev_total),
        delta=format_delta_pct(mom["revenue_delta_pct"]),
        border=True,
    )
    col2.metric(
        "Pedidos",
        format_int(orders_total),
        delta=format_delta_pct(mom["orders_delta_pct"]),
        border=True,
    )
    col3.metric(
        "Ticket Médio",
        format_brl(ticket_avg),
        border=True,
    )
    col4.metric(
        "Receita / Cliente",
        format_brl(arpu),
        border=True,
    )

    # Linha 2 — KPIs secundários
    s_col1, s_col2, s_col3 = st.columns(3)
    s_col1.metric("Clientes Únicos", format_int(clients), border=True)
    s_col2.metric("Produtos Vendidos", format_int(items), border=True)
    s_col3.metric("Taxa de Cancelamento", format_pct(cancel_pct, decimals=2), border=True)

    st.space("small")

    # Gráfico principal: Receita Mensal
    st.subheader(":material/trending_up: Receita Mensal (Pedidos Concluídos)")
    if not monthly_df.empty:
        monthly_plot = monthly_df.copy()
        monthly_plot["receita_fmt"] = monthly_plot["receita"].apply(format_brl)
        fig_monthly = px.area(
            monthly_plot,
            x="mes",
            y="receita",
            markers=True,
            custom_data=["receita_fmt", "pedidos"],
            color_discrete_sequence=[TEAL_PRIMARY],
        )
        fig_monthly.update_traces(
            line={"width": 3, "color": TEAL_PRIMARY},
            fillcolor="rgba(20, 184, 166, 0.16)",
            marker={"size": 7, "color": CYAN_ACCENT, "line": {"color": "#0B131E", "width": 1.5}},
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Receita: %{customdata[0]}<br>"
                "Pedidos: %{customdata[1]}<extra></extra>"
            ),
        )
        fig_monthly.update_layout(xaxis_title="Mês", yaxis_title="Receita (R$)")
        _apply_plotly_theme(fig_monthly, height=340)
        st.plotly_chart(fig_monthly, use_container_width=True)
    else:
        st.info("Sem dados com datas válidas para exibir a série mensal.")

    # Gráfico secundário: Top 5 Cidades
    st.subheader(":material/location_on: Top 5 Cidades que Mais Vendem")
    cities_df = top_cities_by_revenue(filtered_df, limit=5)
    if not cities_df.empty:
        cities_plot = cities_df.iloc[::-1].copy()
        cities_plot["receita_fmt"] = cities_plot["receita"].apply(format_brl)
        cities_plot["part_fmt"] = cities_plot["participacao_pct"].apply(
            lambda val: format_pct(val, decimals=1)
        )
        fig_cities = px.bar(
            cities_plot,
            x="receita",
            y="cidade",
            orientation="h",
            text="receita_fmt",
            custom_data=["receita_fmt", "pedidos", "part_fmt"],
            color_discrete_sequence=[CYAN_ACCENT],
        )
        fig_cities.update_traces(
            marker_color=TEAL_PRIMARY,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Receita: %{customdata[0]}<br>"
                "Pedidos: %{customdata[1]}<br>"
                "Participação: %{customdata[2]}<extra></extra>"
            ),
        )
        max_city_rev = float(cities_plot["receita"].max())
        fig_cities.update_layout(
            xaxis_title="Receita (R$)",
            yaxis_title="",
            xaxis_range=[0, max_city_rev * 1.32],
        )
        _apply_plotly_theme(fig_cities, height=310)
        st.plotly_chart(fig_cities, use_container_width=True)
    else:
        st.info("Sem vendas concluídas para o ranking de cidades.")

    # Linha dupla: Receita por Canal e por Categoria
    left_chart, right_chart = st.columns(2)

    with left_chart:
        st.subheader(":material/storefront: Receita por Canal")
        channel_df = revenue_by_channel(filtered_df)
        if not channel_df.empty:
            ch_plot = channel_df.copy()
            ch_plot["receita_fmt"] = ch_plot["receita"].apply(format_brl)
            ch_plot["ticket_fmt"] = ch_plot["ticket_medio"].apply(format_brl)
            fig_channel = px.pie(
                ch_plot,
                names="canal",
                values="receita",
                hole=0.52,
                custom_data=["receita_fmt", "pedidos", "ticket_fmt"],
                color_discrete_sequence=TEAL_PALETTE,
            )
            fig_channel.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Receita: %{customdata[0]}<br>"
                    "Pedidos: %{customdata[1]}<br>"
                    "Ticket médio: %{customdata[2]}<extra></extra>"
                ),
            )
            _apply_plotly_theme(fig_channel, height=330)
            st.plotly_chart(fig_channel, use_container_width=True)
        else:
            st.info("Sem dados por canal.")

    with right_chart:
        st.subheader(":material/category: Receita por Categoria")
        cat_df = revenue_by_category(filtered_df)
        if not cat_df.empty:
            cat_plot = cat_df.iloc[::-1].copy()
            cat_plot["receita_fmt"] = cat_plot["receita"].apply(format_brl)
            cat_plot["part_fmt"] = cat_plot["participacao_pct"].apply(
                lambda val: format_pct(val, decimals=1)
            )
            fig_cat = px.bar(
                cat_plot,
                x="receita",
                y="categoria",
                orientation="h",
                text="receita_fmt",
                custom_data=["receita_fmt", "pedidos", "part_fmt"],
                color_discrete_sequence=[CYAN_ACCENT],
            )
            fig_cat.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Receita: %{customdata[0]}<br>"
                    "Pedidos: %{customdata[1]}<br>"
                    "Participação: %{customdata[2]}<extra></extra>"
                ),
            )
            max_cat_rev = float(cat_plot["receita"].max())
            fig_cat.update_layout(
                xaxis_title="Receita (R$)",
                yaxis_title="",
                xaxis_range=[0, max_cat_rev * 1.36],
            )
            _apply_plotly_theme(fig_cat, height=330)
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("Sem dados por categoria.")

    # Relatório de Qualidade dos Dados (ETL)
    with st.expander(
        ":material/fact_check: Relatório de Qualidade dos Dados (ETL)", expanded=False
    ):
        if quality_report:
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Linhas brutas", format_int(quality_report["raw_rows"]))
            q2.metric("Linhas limpas", format_int(quality_report["clean_rows"]))
            q3.metric("Duplicados removidos", format_int(quality_report["duplicates_removed"]))
            q4.metric("Datas inválidas (NaT)", format_int(quality_report["invalid_dates_count"]))
            st.caption(
                "**Status padronizados:** "
                f"{format_int(quality_report['status_values_standardized'])} "
                f"(`{', '.join(quality_report['raw_status_variants'])}` → "
                f"`{', '.join(quality_report['clean_status_values'])}`) • "
                "**Período válido:** "
                f"`{quality_report['date_min']}` a `{quality_report['date_max']}`"
            )
        st.markdown("**Amostra da base limpa (`data_processed/sales_clean.csv`):**")
        st.dataframe(filtered_df.head(10), use_container_width=True, hide_index=True)


def _render_tool_xray(
    traces: list[ToolExecutionTrace | dict[str, Any]],
    total_duration_ms: float,
) -> None:
    if not traces:
        return
    label = (
        f"Raio-X do Agente — {len(traces)} ferramenta(s) chamada(s) • {total_duration_ms:.0f} ms"
    )
    with st.expander(label, expanded=False):
        for idx, trace in enumerate(traces, start=1):
            if isinstance(trace, ToolExecutionTrace):
                tool_name = trace.tool_name
                round_number = trace.round_number
                arguments = trace.arguments
                result = trace.result
                duration_ms = trace.duration_ms
            else:
                tool_name = str(trace["tool_name"])
                round_number = int(trace["round_number"])
                arguments = trace["arguments"]
                result = trace["result"]
                duration_ms = float(trace["duration_ms"])

            st.markdown(
                f"**{idx}. `{tool_name}`** — rodada {round_number} • `{duration_ms:.2f} ms`"
            )
            st.caption("Parâmetros enviados:")
            st.code(json.dumps(arguments, ensure_ascii=False, indent=2), language="json")
            st.caption("Retorno calculado em Python:")
            st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")
            if idx < len(traces):
                st.divider()


def _serialize_traces(traces: list[ToolExecutionTrace]) -> list[dict[str, Any]]:
    return [
        {
            "round_number": trace.round_number,
            "tool_name": trace.tool_name,
            "arguments": trace.arguments,
            "result": trace.result,
            "duration_ms": trace.duration_ms,
        }
        for trace in traces
    ]


def _render_chat(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    selected_categories: list[str],
    provider_status: dict[str, Any],
) -> None:
    st.title(":material/chat: Converse com os Dados", anchor=False)
    st.markdown(
        '<p class="dp-hero-subtitle">'
        "Faça perguntas em português. O modelo escolhe quais funções Python chamar e explica os "
        "números calculados — sem inventar valores."
        "</p>",
        unsafe_allow_html=True,
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    ctrl_left, ctrl_right = st.columns([2.6, 1], vertical_alignment="center")
    with ctrl_left:
        use_panel_filter = st.toggle(
            "Aplicar filtro de categorias do painel no chat",
            value=False,
            key="chat_use_panel_filter",
        )
        if use_panel_filter and selected_categories:
            active_df = filtered_df
            st.badge(
                f"Escopo: Filtrado ({', '.join(selected_categories)})",
                icon=":material/filter_alt:",
                color="blue",
            )
        else:
            active_df = full_df
            st.badge(
                "Escopo: Base completa",
                icon=":material/database:",
                color="green",
            )
    with ctrl_right:
        if st.session_state.chat_messages and st.button(
            "Limpar conversa",
            icon=":material/delete_sweep:",
            use_container_width=True,
        ):
            st.session_state.chat_messages = []
            st.rerun()

    if not provider_status["ready"]:
        st.info(
            "Para ativar as respostas com IA, copie `.env.example` para `.env` e informe sua "
            "chave do **OpenRouter** (`OPENROUTER_API_KEY`, padrão gratuito `openrouter/free`), "
            "**Google AI Studio** (`LLM_PROVIDER=gemini` + `GEMINI_API_KEY`) ou **Groq** "
            "(`LLM_PROVIDER=groq` + `GROQ_API_KEY`).",
            icon=":material/info:",
        )

    # Perguntas sugeridas (Quick Prompts)
    st.markdown("**Perguntas rápidas:**")
    pending_prompt: str | None = None
    qp_cols = st.columns(2)
    for idx, prompt_text in enumerate(QUICK_PROMPTS):
        with qp_cols[idx % 2]:
            if st.button(
                prompt_text,
                key=f"quick_prompt_{idx}",
                use_container_width=True,
                icon=":material/bolt:",
            ):
                pending_prompt = prompt_text

    st.divider()

    # Histórico de mensagens
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("tool_traces"):
                _render_tool_xray(msg["tool_traces"], msg.get("total_duration_ms", 0.0))

    typed_prompt = st.chat_input("Pergunte sobre receita, clientes, cidades, canais ou períodos...")
    user_question = pending_prompt or typed_prompt

    if user_question:
        history_snapshot = list(st.session_state.chat_messages)
        st.session_state.chat_messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Consultando métricas em Python..."):
                try:
                    agent_response = run_agent(
                        question=user_question,
                        df=active_df,
                        history=history_snapshot,
                    )
                    st.markdown(agent_response.answer)
                    serialized_traces = _serialize_traces(agent_response.tool_traces)
                    _render_tool_xray(serialized_traces, agent_response.total_duration_ms)
                    st.session_state.chat_messages.append(
                        {
                            "role": "assistant",
                            "content": agent_response.answer,
                            "tool_traces": serialized_traces,
                            "total_duration_ms": agent_response.total_duration_ms,
                        }
                    )
                except LLMConfigurationError as exc:
                    warning_text = f"**Configuração necessária:** {exc}"
                    st.warning(warning_text, icon=":material/key:")
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": warning_text, "tool_traces": []}
                    )
                except LLMServiceError as exc:
                    error_text = f"**Não foi possível consultar o modelo:** {exc}"
                    st.error(error_text, icon=":material/error:")
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": error_text, "tool_traces": []}
                    )


def main() -> None:
    st.set_page_config(
        page_title="Data Pilot — Inteligência de Vendas",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_styles()

    full_df, quality_report = _load_data()
    provider_status = get_configured_provider_status()

    page, selected_categories = _render_sidebar(full_df, provider_status)
    filtered_df = filter_by_category(full_df, selected_categories)

    if page == MENU_DASHBOARD:
        _render_dashboard(filtered_df, selected_categories, quality_report)
    else:
        _render_chat(full_df, filtered_df, selected_categories, provider_status)
