# Data Pilot — Análise Inteligente de Vendas com Agentes de IA

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-14B8A6?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-38BDF8?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42%2B-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Express-3F4F75?logo=plotly&logoColor=white)

O **Data Pilot** é um painel analítico de vendas em Python que também conversa em português: você faz perguntas em linguagem natural e um agente de IA decide **sozinho** quais funções Python chamar para responder com base nos cálculos reais da sua base.

> **Princípio arquitetural:** *o Python calcula, a IA só explica.*
> Por isso, nenhum número é inventado pelo modelo — e até modelos gratuitos funcionam com confiabilidade.

---

## Arquitetura

O projeto foi construído em camadas limpas e **sem frameworks de agentes** (sem LangChain/LlamaIndex), utilizando diretamente a interface de *Function Calling* compatível com OpenRouter, Google AI Studio (Gemini) e Groq:

```mermaid
flowchart LR
    A["src/generate_data.py"] --> B["data/sales.csv"]
    B --> C["src/preprocess.py (ETL)"]
    C --> D["data_processed/sales_clean.csv"]
    C --> E["data_processed/quality_report.json"]
    D --> F["src/metrics.py (Fonte única)"]
    F --> G["src/app.py (Streamlit + Plotly)"]
    F --> H["src/llm.py (Function Calling Agent)"]
    H --> G
```

A mesma camada de funções puras (`src/metrics.py`) alimenta tanto o **Painel de Vendas** quanto as **ferramentas do chat**, garantindo paridade total entre os números exibidos nos cards/gráficos e os respondidos pela IA.

---

## Origem e Estrutura dos Dados

Os dados são gerados de forma **100% determinística** (`seed=42`) por [`src/generate_data.py`](src/generate_data.py), reproduzindo fielmente o schema de 10 colunas do desafio:

| Coluna | Descrição |
| :--- | :--- |
| `pedido_id` | Identificador único do pedido (`PED-0001`, ...) |
| `data` | Data do pedido em 2025 (`AAAA-MM-DD`) |
| `produto` | Nome do produto em português |
| `categoria` | `Eletrônicos`, `Casa Inteligente`, `Acessórios`, `Móveis` ou `Utilidades` |
| `cliente_id` | Identificador do cliente (`CLI-001` a `CLI-320`) |
| `cidade` | 10 cidades brasileiras (ex.: São Paulo, Rio de Janeiro, Belo Horizonte, Curitiba, Brasília) |
| `canal` | `site`, `marketplace`, `aplicativo` ou `loja física` |
| `quantidade` | Quantidade de itens no pedido |
| `preco_unitario` | Preço unitário em reais |
| `status` | Status do pedido (`concluido` ou `cancelado`) |

Para demonstrar o pipeline de ETL na prática, o arquivo bruto `data/sales.csv` inclui **sujeiras controladas**:
- `status` com capitalização e espaços variados (`CONCLUIDO`, `Concluido`, ` Concluido `, `Cancelado`, `CANCELADO`);
- 24 registros com `data-invalida` (convertidos para `NaT`, mantendo `mes` nulo);
- 35 linhas duplicadas exatas anexadas ao final.

O script [`src/preprocess.py`](src/preprocess.py) trata essas inconsistências, cria as colunas `mes` e `receita`, grava `data_processed/sales_clean.csv` com `;` como separador e vírgula como decimal, e salva as estatísticas antes/depois em `data_processed/quality_report.json`.

---

## Ferramentas do Agente (Function Calling)

O agente em [`src/llm.py`](src/llm.py) executa um loop iterativo de até 5 rodadas com as **7 ferramentas** abaixo:

| Ferramenta | Parâmetros | O que calcula |
| :--- | :--- | :--- |
| `sales_summary` | `category?` | KPIs consolidados: receita total, pedidos concluídos, itens vendidos, clientes únicos, ticket médio, receita média/cliente e taxa de cancelamento |
| `monthly_revenue` | `category?` | Série mensal de receita e quantidade de pedidos concluídos (`AAAA-MM`) |
| `cancellation_rate` | `category?` | Taxa de cancelamento (%), pedidos cancelados e total de pedidos |
| `average_revenue_per_client` | `category?` | Receita média por cliente único (pedidos concluídos) |
| `top_cities` | `limit?`, `category?` | Ranking das cidades com maior receita (`limit` de 1 a 20, padrão 5) |
| `revenue_by_channel` | `category?` | Receita, pedidos, ticket médio e participação (%) por canal de venda |
| `metrics_by_period` | `start_date`, `end_date`, `category?` | KPIs consolidados para um intervalo específico de datas (`AAAA-MM-DD`) |

---

## Melhorias Implementadas

Além do escopo base do desafio, este projeto entrega:

- **Nova métrica:** Receita média por cliente (em card no painel e como ferramenta dedicada no chat).
- **Novos gráficos (Plotly):** Top 5 cidades que mais vendem, Receita por canal (donut) e Receita por categoria, além da série de receita mensal.
- **Novas intenções com parâmetros:** ferramentas com filtro opcional por categoria, ranking parametrizável (`limit`) e consulta por período de datas (`start_date`, `end_date`).
- **Multi-tool calling puro:** o modelo pode combinar várias ferramentas na mesma pergunta (ex.: comparar 1º vs 2º semestre).
- **Raio-X do Agente (Observabilidade):** expander em cada resposta mostrando quais funções Python foram chamadas, os parâmetros JSON enviados, o retorno calculado e o tempo de execução.
- **Toggle de escopo no Chat + Quick Prompts:** 4 botões de perguntas rápidas e alternância explícita entre base completa ou categorias filtradas na barra lateral.
- **Relatório de Qualidade dos Dados (ETL):** métricas de limpeza antes/depois exibidas no painel + exportação CSV dos dados filtrados.
- **Formatação pt-BR e Tema Dark Azul-Petróleo:** valores em `R$ 1.234,56`, percentuais com vírgula e identidade visual escura em `.streamlit/config.toml`.
- **Suporte multi-provedor via `.env`:** `openrouter/free` como padrão do desafio, com troca direta para **Google AI Studio (Gemini)** ou **Groq**, além de retry automático e mensagens claras de erro/rate limit.
- **Qualidade de engenharia:** testes automatizados com `pytest` (incluindo teste de paridade `Painel == Chat` e `AppTest` do Streamlit), lint/formatação com `ruff` e pipeline de CI em `.github/workflows/ci.yml`.

---

## Estrutura do Projeto

```text
data-pilot/
├── .github/workflows/ci.yml        # Pipeline CI (ruff, ETL e pytest)
├── .streamlit/config.toml          # Tema dark azul-petróleo
├── data/sales.csv                  # Base bruta gerada (10 colunas, vírgula)
├── data_processed/
│   ├── sales_clean.csv             # Base limpa (sep=';', decimal=',')
│   └── quality_report.json         # Métricas antes/depois do ETL
├── docs/
│   ├── painel.png                  # Print real do Painel de Vendas
│   └── chat.png                    # Print real do chat com o Raio-X do Agente
├── src/
│   ├── __init__.py
│   ├── generate_data.py            # Gerador sintético determinístico (seed=42)
│   ├── preprocess.py               # ETL e relatório de qualidade
│   ├── formatting.py               # Formatação monetária e numérica pt-BR
│   ├── metrics.py                  # Funções puras de negócio (Decimal)
│   ├── llm.py                      # Loop de function calling (sem framework)
│   └── app.py                      # Interface Streamlit + gráficos Plotly
├── tests/
│   ├── test_preprocess.py          # Testes do gerador e ETL
│   ├── test_metrics.py             # Testes das métricas e formatação
│   ├── test_llm.py                 # Testes do agente e paridade Painel == Chat
│   └── test_app.py                 # Teste headless da UI (AppTest)
├── main.py                         # Ponto de entrada do Streamlit
├── pyproject.toml                  # Configuração do projeto, uv, pytest e ruff
├── requirements.txt                # Dependências de runtime (compatível com pip)
├── .env.example                    # Modelo de variáveis de ambiente
└── .gitignore                      # Protege o .env e artefatos locais
```

---

## Como Instalar e Executar

### 1. Pré-requisitos
- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/) (recomendado) ou `pip`

### 2. Instale as dependências

Com **uv**:
```bash
uv sync --dev
```

Ou com **pip** (`venv`):
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### 3. Configure o `.env`

Copie o arquivo de exemplo (o `.env` está no `.gitignore` e nunca deve ser versionado):

```bash
cp .env.example .env
```

Escolha um provedor no `.env`:

- **OpenRouter (padrão gratuito do desafio):**
  ```dotenv
  OPENROUTER_API_KEY=sua_chave_openrouter
  OPENROUTER_MODEL=openrouter/free
  ```
- **Google AI Studio (Gemini — tier gratuito com ótimo *tool calling*):**
  ```dotenv
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=sua_chave_gemini
  GEMINI_MODEL=gemini-3.5-flash-lite
  ```
- **Groq (opcional):**
  ```dotenv
  LLM_PROVIDER=groq
  GROQ_API_KEY=sua_chave_groq
  GROQ_MODEL=llama-3.3-70b-versatile
  ```

### 4. Gere os dados e execute o ETL (opcional — os arquivos já vêm prontos)

```bash
uv run src/generate_data.py
uv run src/preprocess.py
```

### 5. Execute o painel Streamlit

> Sempre execute com `streamlit run`, e não diretamente como `python main.py`.

```bash
uv run streamlit run main.py
```

### 6. Rode lint e testes automatizados

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

---

## Prints da Aplicação

### Painel de Vendas (Dark Azul-Petróleo)
KPIs principais com variação mês a mês (MoM), exportação CSV, filtros globais por categoria e série mensal de receita.

![Painel de Vendas](docs/painel.png)

### Converse com os Dados + Raio-X do Agente
Resposta real gerada pelo modelo (`gemini-3.5-flash-lite`) usando as mesmas funções Python do painel (`sales_summary` e `average_revenue_per_client`), com auditoria das chamadas no **Raio-X do Agente**.

![Converse com os Dados com Raio-X do Agente](docs/chat.png)
