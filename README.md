# DataLens AI

An autonomous data analytics agent built with Claude AI and Streamlit. Upload any SQLite or DuckDB database and ask questions in plain English — the agent queries, visualises, profiles, cleans, and models your data automatically.

## Screenshots

### Chat — natural language queries with auto-generated charts
![Chat with chart](screenshots/chat-chart.png)

### Chat — structured table answers
![Chat with table](screenshots/chat-table.png)

### Data Profile — correlation heatmap
![Correlation heatmap](screenshots/data-profile-correlation.png)

### Data Profile — table selector
![Data profile tables](screenshots/data-profile-tables.png)

### ML Studio — model configuration
![ML Studio config](screenshots/ml-studio-config.png)

### ML Studio — results and feature importances
![ML Studio results](screenshots/ml-studio-results.png)

### Remote Database — multi-connector support
![Remote DB connector](screenshots/remote-db-connector.png)

### Chat connected to PostgreSQL
![PostgreSQL chat](screenshots/chat-postgresql.png)

## Features

- **Chat interface** — ask questions in natural language, get SQL results and charts
- **Data Profiling** — statistical overview: nulls, distributions, correlations
- **Data Cleaning** — impute nulls, remove duplicates, coerce types
- **Outlier Detection** — IQR and Z-score anomaly detection
- **Feature Selection** — rank columns by importance for a target variable
- **ML Studio** — train regression and classification models (scikit-learn)
- **Autonomous Mode** — give a high-level goal; the agent plans, executes, and reflects
- **PDF Export** — download formatted reports with SQL, results, and key findings

## Tech Stack

- [Anthropic Claude](https://anthropic.com) (`claude-sonnet-4-6`) — reasoning and tool use
- [Streamlit](https://streamlit.io) — UI
- [DuckDB](https://duckdb.org) / SQLite — query engine
- [Plotly](https://plotly.com) — interactive charts
- [scikit-learn](https://scikit-learn.org) — machine learning
- [fpdf2](https://py-pdf.github.io/fpdf2/) — PDF generation
- [dbt](https://www.getdbt.com) — data transformation models

## Getting Started

### Prerequisites

- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com)

### Installation

```bash
git clone https://github.com/DolasPooja99/datalens-ai.git
cd datalens-ai
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_api_key_here
```

### Run

```bash
streamlit run src/app.py
```

Or use the helper script:

```bash
./run.sh
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Project Structure

```
datalens-ai/
├── src/
│   ├── app.py          # Streamlit UI
│   ├── agent.py        # Claude tool-use agent loop
│   ├── planner.py      # Autonomous plan/reflect logic
│   ├── memory.py       # Persistent analysis memory
│   ├── skills/         # Skill registry + 8 skill wrappers
│   └── tools/          # Core tool implementations
├── tests/              # pytest test suite (196 tests)
├── dbt/                # dbt transformation models
├── .streamlit/         # Streamlit theme config
├── requirements.txt
└── run.sh
```

## Tests

```bash
pytest tests/ -v
```

196 tests covering all tools, skills, memory, planner, and chart generation.

## Rate Limits

The app uses `claude-sonnet-4-6` which has a 30,000 input token per minute limit on the standard tier. Complex multi-tool queries can approach this limit. If you hit a rate limit error, wait 60 seconds and retry — the token bucket resets every minute.
