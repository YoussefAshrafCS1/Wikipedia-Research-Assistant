"""
Wikipedia Research & Quick Summary Assistant  —  Backend API
============================================================

A small FastAPI service that:
  1. Pulls a live article from Wikipedia
  2. Summarises it into bullet points (tone depends on the chosen persona)
  3. Measures how hard/long the text is to read
  4. Suggests related topics to read next
  5. Writes a multiple-choice quiz
  6. Exports everything as a Markdown study deck

Run it with:   uvicorn main:app --reload
API docs at:   http://127.0.0.1:8000/docs
"""

# ---------------------------------------------------------------------------
# SECTION 0 — Imports
# ---------------------------------------------------------------------------
import json
import os
import re
from enum import Enum
from typing import List, Optional

import wikipedia                                   # plain Wikipedia library (used for links)
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# LangChain pieces
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Load GROQ_API_KEY from the .env file sitting next to this script
load_dotenv()
# Wikipedia rejects generic User-Agents and returns an HTML error page, which
# the library then tries to parse as JSON. Identify ourselves properly.
wikipedia.set_user_agent("WikiStudyAssistant/1.0 (student coursework project; https://github.com/YoussefAshrafCS1/Wikipedia-Research-Assistant)")
wikipedia.wikipedia.API_URL = "https://en.wikipedia.org/w/api.php"

MODEL_NAME = "openai/gpt-oss-120b"
WORDS_PER_MINUTE = 200          # average adult silent reading speed
MAX_ARTICLE_CHARS = 6000        # keep prompts small so we stay fast and cheap


# ---------------------------------------------------------------------------
# SECTION 1 — FastAPI app + CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Wikipedia Research & Quick Summary Assistant",
    description="Turns any Wikipedia topic into a summary, metrics, quiz and study deck.",
    version="1.0.0",
)

# CORS lets the HTML page (opened on a different port) call this API.
# For coursework "*" is fine; a real deployment should list exact origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# SECTION 2 — Pydantic models (the "shape" of our requests and responses)
# ---------------------------------------------------------------------------
class PersonaEnum(str, Enum):
    """The two audiences the assistant can write for."""
    beginner = "beginner"
    academic = "academic"


class TopicRequest(BaseModel):
    """Body of POST /api/research"""
    topic: str = Field(..., min_length=2, examples=["Photosynthesis"])
    persona: PersonaEnum = PersonaEnum.beginner


class QuizItem(BaseModel):
    question: str
    options: List[str]
    answer: str            # the letter, e.g. "B"
    explanation: str


class ReadingMetrics(BaseModel):
    word_count: int
    sentence_count: int
    reading_time_minutes: float
    complexity_score: float      # Flesch Reading Ease (0–100, higher = easier)
    complexity_label: str        # human-friendly version of the score


class VocabItem(BaseModel):
    term: str
    definition: str


class ResearchResponse(BaseModel):
    """Body returned by POST /api/research"""
    topic: str
    persona: PersonaEnum
    page_title: str
    page_url: str
    summary_points: List[str]
    vocabulary: List[VocabItem]
    metrics: ReadingMetrics
    related_topics: List[str]
    quiz: List[QuizItem]


class ExportRequest(BaseModel):
    """Body of POST /api/export — the frontend sends back what it already has."""
    topic: str
    persona: PersonaEnum
    page_url: str = ""
    summary_points: List[str] = []
    vocabulary: List[VocabItem] = []
    metrics: Optional[ReadingMetrics] = None
    related_topics: List[str] = []
    quiz: List[QuizItem] = []


class ExportResponse(BaseModel):
    filename: str
    markdown: str


# ---------------------------------------------------------------------------
# SECTION 3 — Audience persona router
# ---------------------------------------------------------------------------
# Each persona is just a temperature + a style instruction. Keeping them in one
# dictionary means adding a third persona later is a two-line change.
PERSONA_SETTINGS = {
    PersonaEnum.beginner: {
        "label": "ELI5 / Beginner Mode",
        "temperature": 0.3,
        "style": (
            "Write for a curious 12-year-old. Use short sentences and everyday words. "
            "Explain every technical term the moment you use it, and include at least one "
            "fun real-world analogy. Never assume prior knowledge."
        ),
        "bullet_count": 5,
    },
    PersonaEnum.academic: {
        "label": "Academic Research Mode",
        "temperature": 0.2,
        "style": (
            "Write for a university student. Use a formal, precise register and correct "
            "domain terminology. Prioritise mechanisms, causes, significance and scholarly "
            "debate over surface description. Do not simplify or use analogies."
        ),
        "bullet_count": 7,
    },
}


def get_llm(persona: PersonaEnum) -> ChatGroq:
    """Build a Groq chat model configured for the chosen persona."""
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is missing. Add it to your .env file and restart the server.",
        )
    return ChatGroq(
        model=MODEL_NAME,
        temperature=PERSONA_SETTINGS[persona]["temperature"],
        max_tokens=1500,
    )


# ---------------------------------------------------------------------------
# SECTION 4 — Small helpers
# ---------------------------------------------------------------------------
def parse_json_from_llm(raw_text: str) -> dict:
    """
    LLMs like to wrap JSON in ```json fences or add a friendly sentence first.
    This grabs the outermost {...} block and parses it.
    Returns {} if nothing valid was found, so the API never crashes on bad output.
    """
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def count_syllables(word: str) -> int:
    """
    Rough syllable counter: count groups of vowels, then drop a silent trailing 'e'.
    Not linguistically perfect, but accurate enough for a readability score.
    """
    word = word.lower().strip(".,!?;:()\"'")
    if not word:
        return 0
    vowel_groups = re.findall(r"[aeiouy]+", word)
    syllables = len(vowel_groups)
    if word.endswith("e") and syllables > 1:
        syllables -= 1
    return max(syllables, 1)


# ---------------------------------------------------------------------------
# SECTION 5 — TOOL 1: wikipedia_search
# ---------------------------------------------------------------------------
def wikipedia_search(topic: str) -> dict:
    """
    Fetch live article context for a topic.

    Uses LangChain's WikipediaQueryRun for the article text, and the raw
    `wikipedia` library to resolve the exact page title and URL.

    Returns: {"title": str, "url": str, "content": str}
    """
    # LangChain wrapper: 1 top result, generous character limit
    api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=MAX_ARTICLE_CHARS)
    search_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
    content = search_tool.run(topic)

    if not content or content.startswith("No good Wikipedia Search Result"):
        raise HTTPException(status_code=404, detail=f"No Wikipedia article found for '{topic}'.")

    # Resolve the canonical title/URL so we can link the user to the real page
    title, url = topic, ""
    try:
        page = wikipedia.page(topic, auto_suggest=True)
        title, url = page.title, page.url
    except wikipedia.DisambiguationError as e:
        # Ambiguous term (e.g. "Mercury") — take the first suggested page
        try:
            page = wikipedia.page(e.options[0], auto_suggest=False)
            title, url = page.title, page.url
        except Exception:
            pass
    except Exception:
        pass  # keep the LangChain text even if the title lookup fails

    return {"title": title, "url": url, "content": content}


# ---------------------------------------------------------------------------
# SECTION 6 — TOOL 2: summarise into bullets + vocabulary
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a research assistant that turns encyclopedia articles into study notes.\n"
     "AUDIENCE STYLE: {style}\n\n"
     "Use ONLY facts present in the article text. Never invent details.\n"
     "Reply with raw JSON only — no markdown fences, no commentary:\n"
     '{{"summary_points": ["...", "..."], '
     '"vocabulary": [{{"term": "...", "definition": "..."}}]}}\n'
     "Give exactly {bullet_count} summary points and 4 vocabulary terms."),
    ("human", "TOPIC: {topic}\n\nARTICLE TEXT:\n{article}"),
])


def summarize_article(topic: str, article: str, persona: PersonaEnum) -> dict:
    """Ask the LLM for bullet-point takeaways and key vocabulary."""
    settings = PERSONA_SETTINGS[persona]

    # LangChain Expression Language: prompt -> model -> plain string
    chain = SUMMARY_PROMPT | get_llm(persona) | StrOutputParser()
    raw = chain.invoke({
        "style": settings["style"],
        "bullet_count": settings["bullet_count"],
        "topic": topic,
        "article": article,
    })

    data = parse_json_from_llm(raw)
    return {
        "summary_points": data.get("summary_points", []),
        "vocabulary": data.get("vocabulary", []),
    }


# ---------------------------------------------------------------------------
# SECTION 7 — TOOL 3: generate_study_quiz
# ---------------------------------------------------------------------------
QUIZ_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write multiple-choice quiz questions for students.\n"
     "AUDIENCE STYLE: {style}\n\n"
     "Rules:\n"
     "- Base every question STRICTLY on the article text provided. No outside knowledge.\n"
     "- Write exactly 4 questions, each with 4 options labelled 'A) ', 'B) ', 'C) ', 'D) '.\n"
     "- Wrong options must be plausible, not silly.\n"
     "- 'answer' is the single correct letter.\n\n"
     "Reply with raw JSON only — no markdown fences, no commentary:\n"
     '{{"quiz": [{{"question": "...", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], '
     '"answer": "A", "explanation": "..."}}]}}'),
    ("human", "TOPIC: {topic}\n\nARTICLE TEXT:\n{article}"),
])


def generate_study_quiz(topic: str, article: str, persona: PersonaEnum) -> List[dict]:
    """Generate 3–5 multiple-choice questions with an answer key."""
    chain = QUIZ_PROMPT | get_llm(persona) | StrOutputParser()
    raw = chain.invoke({
        "style": PERSONA_SETTINGS[persona]["style"],
        "topic": topic,
        "article": article,
    })

    quiz = parse_json_from_llm(raw).get("quiz", [])

    # Defensive clean-up: drop anything malformed so the response model validates
    clean = []
    for item in quiz:
        if item.get("question") and len(item.get("options", [])) >= 2:
            clean.append({
                "question": item["question"],
                "options": item["options"],
                "answer": str(item.get("answer", "A")).strip().upper()[:1],
                "explanation": item.get("explanation", ""),
            })
    return clean[:5]


# ---------------------------------------------------------------------------
# SECTION 8 — TOOL 4: calculate_reading_metrics  (pure Python, no LLM)
# ---------------------------------------------------------------------------
def calculate_reading_metrics(text: str) -> dict:
    """
    Measure the article with the Flesch Reading Ease formula:

        206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)

    Higher score = easier to read. ~60–70 is standard prose; below 30 is dense
    academic writing.
    """
    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]

    word_count = len(words)
    sentence_count = max(len(sentences), 1)      # never divide by zero

    if word_count == 0:
        return {
            "word_count": 0, "sentence_count": 0, "reading_time_minutes": 0.0,
            "complexity_score": 0.0, "complexity_label": "No text",
        }

    syllable_count = sum(count_syllables(w) for w in words)

    words_per_sentence = word_count / sentence_count
    syllables_per_word = syllable_count / word_count
    score = 206.835 - (1.015 * words_per_sentence) - (84.6 * syllables_per_word)
    score = round(max(0.0, min(100.0, score)), 1)   # clamp into 0–100

    # Translate the number into something a reader actually understands
    if score >= 70:
        label = "Easy — plain everyday English"
    elif score >= 50:
        label = "Moderate — standard encyclopedia prose"
    elif score >= 30:
        label = "Difficult — college level"
    else:
        label = "Very difficult — dense academic text"

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "reading_time_minutes": round(word_count / WORDS_PER_MINUTE, 1),
        "complexity_score": score,
        "complexity_label": label,
    }


# ---------------------------------------------------------------------------
# SECTION 9 — TOOL 5: fetch_related_wiki_topics
# ---------------------------------------------------------------------------
# Wikipedia pages link to hundreds of housekeeping pages. These patterns filter
# out the noise so we only suggest real "next reading" topics.
NOISE_PATTERNS = (
    "list of", "index of", "category:", "template:", "portal:", "wikipedia:",
    "isbn", "doi (", "digital object identifier", "international standard",
)


def fetch_related_wiki_topics(page_title: str, article_text: str, limit: int = 5) -> List[str]:
    """
    Discover 3–5 related topics to read next.

    Strategy: take the page's outgoing links, throw away housekeeping pages,
    then prefer links that are actually mentioned in the article summary —
    those are the concepts the article itself leans on.
    """
    try:
        page = wikipedia.page(page_title, auto_suggest=False)
        links = page.links
    except Exception:
        # Fallback: a plain search usually returns sibling topics
        try:
            return [t for t in wikipedia.search(page_title, results=limit + 1)
                    if t.lower() != page_title.lower()][:limit]
        except Exception:
            return []

    lowered_article = article_text.lower()
    mentioned, other = [], []

    for link in links:
        low = link.lower()
        if any(pattern in low for pattern in NOISE_PATTERNS):
            continue
        if low == page_title.lower() or link.isdigit():
            continue
        (mentioned if low in lowered_article else other).append(link)

    return (mentioned + other)[:limit]


# ---------------------------------------------------------------------------
# SECTION 10 — TOOL 6: export_study_deck_markdown
# ---------------------------------------------------------------------------
def export_study_deck_markdown(data: ExportRequest) -> str:
    """Format everything into a clean Markdown string ready to save as .md"""
    persona_label = PERSONA_SETTINGS[data.persona]["label"]
    lines: List[str] = []

    lines.append(f"# Study Deck: {data.topic}")
    lines.append("")
    lines.append(f"*Mode: {persona_label}*")
    if data.page_url:
        lines.append(f"*Source: [{data.page_url}]({data.page_url})*")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Key takeaways ---
    lines.append("## Key takeaways")
    lines.append("")
    for point in data.summary_points:
        lines.append(f"- {point}")
    lines.append("")

    # --- Vocabulary ---
    if data.vocabulary:
        lines.append("## Vocabulary")
        lines.append("")
        for item in data.vocabulary:
            lines.append(f"- **{item.term}** — {item.definition}")
        lines.append("")

    # --- Reading metrics ---
    if data.metrics:
        m = data.metrics
        lines.append("## Reading metrics")
        lines.append("")
        lines.append("| Measure | Value |")
        lines.append("| --- | --- |")
        lines.append(f"| Word count | {m.word_count} |")
        lines.append(f"| Sentences | {m.sentence_count} |")
        lines.append(f"| Reading time | {m.reading_time_minutes} min at {WORDS_PER_MINUTE} wpm |")
        lines.append(f"| Reading ease | {m.complexity_score} — {m.complexity_label} |")
        lines.append("")

    # --- Related topics ---
    if data.related_topics:
        lines.append("## Read next")
        lines.append("")
        for topic in data.related_topics:
            slug = topic.replace(" ", "_")
            lines.append(f"- [{topic}](https://en.wikipedia.org/wiki/{slug})")
        lines.append("")

    # --- Quiz (questions first, answer key at the bottom so you can self-test) ---
    if data.quiz:
        lines.append("## Quiz")
        lines.append("")
        for i, item in enumerate(data.quiz, start=1):
            lines.append(f"**{i}. {item.question}**")
            lines.append("")
            for option in item.options:
                lines.append(f"- {option}")
            lines.append("")

        lines.append("### Answer key")
        lines.append("")
        for i, item in enumerate(data.quiz, start=1):
            lines.append(f"{i}. **{item.answer}** — {item.explanation}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SECTION 11 — API endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    """Quick way to confirm the server is up and the API key is loaded."""
    return {"status": "ok", "model": MODEL_NAME, "groq_key_loaded": bool(os.getenv("GROQ_API_KEY"))}


@app.post("/api/research", response_model=ResearchResponse)
def research(request: TopicRequest):
    """
    The main endpoint. Runs the whole pipeline:
    search -> summarise -> measure -> find related -> quiz
    """
    # 1. Live context from Wikipedia
    page = wikipedia_search(request.topic)

    # 2 & 3. LLM work (tone controlled by the persona router)
    summary = summarize_article(request.topic, page["content"], request.persona)
    quiz = generate_study_quiz(request.topic, page["content"], request.persona)

    # 4. Pure-Python analysis of the source article
    metrics = calculate_reading_metrics(page["content"])

    # 5. Where to read next
    related = fetch_related_wiki_topics(page["title"], page["content"])

    return ResearchResponse(
        topic=request.topic,
        persona=request.persona,
        page_title=page["title"],
        page_url=page["url"],
        summary_points=summary["summary_points"],
        vocabulary=summary["vocabulary"],
        metrics=ReadingMetrics(**metrics),
        related_topics=related,
        quiz=[QuizItem(**q) for q in quiz],
    )


@app.post("/api/export", response_model=ExportResponse)
def export(request: ExportRequest):
    """Turn a finished research result into a downloadable Markdown file."""
    markdown = export_study_deck_markdown(request)

    # Make a safe filename: "Black holes" -> "black_holes_study_deck.md"
    safe = re.sub(r"[^a-z0-9]+", "_", request.topic.lower()).strip("_") or "study"
    return ExportResponse(filename=f"{safe}_study_deck.md", markdown=markdown)


# ---------------------------------------------------------------------------
# SECTION 12 — Serve the frontend (optional convenience)
# ---------------------------------------------------------------------------
# If index.html sits in the same folder, visiting http://127.0.0.1:8000/
# will open the app directly — no second server needed.
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402


@app.get("/", response_class=HTMLResponse)
def serve_index():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return HTMLResponse("<h1>API is running</h1><p>Open <a href='/docs'>/docs</a>.</p>")


@app.get("/script.js")
def serve_script():
    if os.path.exists("script.js"):
        return FileResponse("script.js", media_type="application/javascript")
    raise HTTPException(status_code=404, detail="script.js not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
