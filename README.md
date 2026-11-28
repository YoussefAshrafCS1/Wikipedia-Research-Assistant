# Wikipedia Research & Quick Summary Assistant

An interactive research assistant that pulls live Wikipedia articles, summarises them into bullet points for a chosen audience, measures readability, suggests what to read next, generates a practice quiz, and exports everything as a Markdown study deck.

Built as a team project during the ConnectX Summer Training at Ain Shams University (August 2026).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white) ![Groq](https://img.shields.io/badge/Groq-F55036)

## How it works

```
Browser  ──POST /api/research──▶  FastAPI
                                    │
                                    ├─ wikipedia_search()          live article text
                                    ├─ summarize_article()         LLM: bullets + vocabulary
                                    ├─ generate_study_quiz()       LLM: 4 multiple-choice questions
                                    ├─ calculate_reading_metrics() pure Python
                                    └─ fetch_related_wiki_topics() outgoing links
                                    │
Browser  ◀──────── JSON ────────────┘

Browser  ──POST /api/export───▶  export_study_deck_markdown()  ──▶  .md download
```

- **Backend**: FastAPI with Pydantic request and response models, LangChain prompt chains running on Groq-hosted models, and the `wikipedia` library for article lookup (including disambiguation handling)
- **Frontend**: a single HTML page and plain JavaScript using `fetch()`
- **Robust LLM output**: `parse_json_from_llm()` fails gracefully when the model returns invalid JSON instead of crashing the request

### Persona router

`PERSONA_SETTINGS` in `main.py` maps each audience to a temperature and a style instruction that is injected into every prompt:

| Persona | Temperature | Style |
|---|---|---|
| ELI5 / Beginner | 0.3 | Short sentences, everyday words, analogies, 5 bullets |
| Academic Research | 0.2 | Formal register, precise terminology, mechanisms, 7 bullets |

Adding another persona is a single dictionary entry.

### Readability score

`calculate_reading_metrics()` implements the Flesch Reading Ease formula:

```
206.835 − 1.015 × (words / sentences) − 84.6 × (syllables / words)
```

Syllables are counted with a vowel-group heuristic: approximate, but consistent enough for comparing articles.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status, model name, and whether the Groq key is loaded |
| `POST` | `/api/research` | Topic + persona in; summary, vocabulary, quiz, readability and related topics out |
| `POST` | `/api/export` | Returns the research results as a Markdown study deck |

Interactive docs are served at `/docs`.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then paste your free key from https://console.groq.com
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. `main.py` serves the UI itself, so there's no second server to start.
