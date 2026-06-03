# 🧠 AI Prompt Engine

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/Web_UI-Built--in-61dafb?logo=react&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Tests](https://img.shields.io/badge/Tests-PyTest-orange?logo=pytest&logoColor=white)

A comprehensive prompt engineering toolkit with **templates**, **versioning**, **A/B testing**, and a built-in **web UI**. Manage your prompts like code.

## ✨ Features

- **Template Engine** — Jinja2-powered templates with automatic variable detection
- **Version Control** — Track every change to your prompts with full history
- **A/B Testing** — Compare prompt variants with weighted traffic splitting
- **Web UI** — Interactive editor with live preview and execution
- **CLI Tool** — Command-line interface for power users
- **REST API** — Full API for integration with your workflows
- **Prompt Chains** — Chain multiple prompts together, passing outputs as inputs
- **Performance Metrics** — Track latency, token usage, and quality scores

## 🚀 Quick Start

### Install

```bash
git clone https://github.com/Farizrmd/ai-prompt-engine.git
cd ai-prompt-engine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your OpenAI API key
```

### Web UI

```bash
uvicorn src.main:app --port 8001
# Open http://localhost:8001
```

### CLI

```bash
# Create a prompt
python -m src.cli.cli create \
  --name "code-review" \
  --template "Review this {{language}} code:\n\n{{code}}" \
  --system "You are an expert code reviewer." \
  --category code

# List prompts
python -m src.cli.cli list

# Render with variables
python -m src.cli.cli render PROMPT_ID -v language=Python -v code="print('hello')"

# Execute
python -m src.cli.cli run PROMPT_ID -v language=Python -v code="print('hello')"
```

## 📡 API Reference

### Prompts

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/prompts` | List all prompts |
| POST | `/api/prompts` | Create new prompt |
| GET | `/api/prompts/{id}` | Get prompt details |
| PUT | `/api/prompts/{id}` | Update (new version) |
| POST | `/api/prompts/{id}/run` | Execute prompt |

### A/B Testing

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/experiments` | Create experiment |
| POST | `/api/experiments/{id}/start` | Start experiment |
| POST | `/api/experiments/{id}/stop` | Stop experiment |
| POST | `/api/experiments/{id}/run` | Run single test |
| GET | `/api/experiments/{id}/results` | Get results |

### Direct Execution

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/run` | Execute template directly |

## 🐳 Docker

```bash
docker build -t ai-prompt-engine .
docker run -p 8001:8001 --env-file .env ai-prompt-engine
```

## 📁 Project Structure

```
ai-prompt-engine/
├── src/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + Web UI
│   ├── config.py             # Configuration
│   ├── database.py           # SQLAlchemy models
│   ├── templates/
│   │   └── engine.py         # Template engine + execution
│   ├── ab_testing/
│   │   └── engine.py         # A/B test engine
│   └── cli/
│       └── cli.py            # Click CLI
├── tests/
│   └── test_engine.py
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
└── requirements.txt
```

## License

MIT © Farizrmd
