/* =========================================================================
   Wikipedia Research & Quick Summary Assistant — Frontend logic
   Plain ES6 JavaScript. No frameworks, no build step.

   What this file does:
     1. Reads the topic + persona from the form
     2. POSTs them to the FastAPI backend
     3. Paints the results on the page
     4. POSTs the results back to /api/export to get a .md file to download
   ========================================================================= */

// Change this if your backend runs on a different port.
const API_BASE = "http://127.0.0.1:8000";

// --- Grab the elements we need once, up front ---------------------------
const topicInput    = document.getElementById("topicInput");
const personaSelect = document.getElementById("personaSelect");
const researchBtn   = document.getElementById("researchBtn");
const downloadBtn   = document.getElementById("downloadBtn");
const statusEl      = document.getElementById("status");
const resultsEl     = document.getElementById("results");

// Holds the most recent response so the download button can reuse it.
let currentResult = null;


/* =========================================================================
   HELPERS
   ========================================================================= */

/** Show a message under the search panel. type is "info" or "error". */
function showStatus(message, type = "info") {
  statusEl.className = type === "error" ? "status error" : "status";
  statusEl.innerHTML = message;
  statusEl.classList.remove("hidden");
}

function hideStatus() {
  statusEl.classList.add("hidden");
}

/** Escape user/LLM text before putting it in innerHTML — prevents broken markup. */
function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}


/* =========================================================================
   1. RESEARCH — POST /api/research
   ========================================================================= */
async function runResearch() {
  const topic = topicInput.value.trim();

  if (topic.length < 2) {
    showStatus("Enter a topic with at least 2 characters.", "error");
    return;
  }

  // Lock the UI while the request is in flight
  researchBtn.disabled = true;
  researchBtn.textContent = "Researching…";
  resultsEl.classList.add("hidden");
  showStatus('Reading Wikipedia and writing your notes<span class="blink">_</span>');

  try {
    const response = await fetch(`${API_BASE}/api/research`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic: topic,
        persona: personaSelect.value,   // "beginner" or "academic"
      }),
    });

    if (!response.ok) {
      // FastAPI puts the reason in a "detail" field
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail || `Request failed (${response.status}).`);
    }

    currentResult = await response.json();
    renderResults(currentResult);
    hideStatus();

  } catch (error) {
    // A failed fetch with no response usually means the server isn't running
    const message = error.message === "Failed to fetch"
      ? `Can't reach the API at ${API_BASE}. Start it with: uvicorn main:app --reload`
      : error.message;
    showStatus(message, "error");

  } finally {
    researchBtn.disabled = false;
    researchBtn.textContent = "Research";
  }
}


/* =========================================================================
   2. RENDERING
   ========================================================================= */
function renderResults(data) {
  renderHeader(data);
  renderSummary(data.summary_points);
  renderVocabulary(data.vocabulary);
  renderMetrics(data.metrics);
  renderRelated(data.related_topics);
  renderQuiz(data.quiz);

  resultsEl.classList.remove("hidden");
}

function renderHeader(data) {
  const title = escapeHtml(data.page_title);
  document.getElementById("articleTitle").innerHTML = data.page_url
    ? `<a href="${data.page_url}" target="_blank" rel="noopener">${title}</a>`
    : title;

  const modeLabel = data.persona === "beginner"
    ? "Beginner Mode"
    : "Academic Research Mode";
  document.getElementById("modeNote").textContent = `Written in ${modeLabel}`;
}

function renderSummary(points) {
  const list = document.getElementById("summaryList");
  list.innerHTML = "";

  if (!points || points.length === 0) {
    list.innerHTML = "<li>No summary came back. Try rewording the topic.</li>";
    return;
  }

  points.forEach(point => {
    const li = document.createElement("li");
    li.textContent = point;
    list.appendChild(li);
  });
}

function renderVocabulary(vocabulary) {
  const block = document.getElementById("vocabBlock");
  const list  = document.getElementById("vocabList");
  list.innerHTML = "";

  // Hide the whole section if there's nothing to show
  if (!vocabulary || vocabulary.length === 0) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");

  vocabulary.forEach(item => {
    const dt = document.createElement("dt");
    dt.textContent = item.term;
    const dd = document.createElement("dd");
    dd.textContent = item.definition;
    list.append(dt, dd);
  });
}

function renderMetrics(metrics) {
  const row = document.getElementById("metricsRow");

  // Each readout is one { key, value } pair
  const readouts = [
    { key: "Words",         value: metrics.word_count.toLocaleString() },
    { key: "Sentences",     value: metrics.sentence_count },
    { key: "Read time",     value: `${metrics.reading_time_minutes}m` },
    { key: "Reading ease",  value: metrics.complexity_score },
  ];

  row.innerHTML = readouts.map(r => `
    <div class="metric">
      <span class="value">${escapeHtml(String(r.value))}</span>
      <span class="key">${r.key}</span>
    </div>
  `).join("");

  document.getElementById("complexityNote").textContent =
    `${metrics.complexity_label} · reading time assumes 200 words per minute.`;
}

function renderRelated(topics) {
  const container = document.getElementById("relatedList");
  container.innerHTML = "";

  if (!topics || topics.length === 0) {
    container.innerHTML = "<span class='complexity-note'>No related topics found.</span>";
    return;
  }

  topics.forEach(topic => {
    const link = document.createElement("a");
    link.href = `https://en.wikipedia.org/wiki/${encodeURIComponent(topic.replace(/ /g, "_"))}`;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = topic;
    container.appendChild(link);
  });
}

function renderQuiz(quiz) {
  const container = document.getElementById("quizList");
  container.innerHTML = "";

  if (!quiz || quiz.length === 0) {
    container.innerHTML = "<p class='complexity-note'>No quiz was generated for this article.</p>";
    return;
  }

  quiz.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "question";

    // Question text
    const question = document.createElement("p");
    question.className = "q";
    question.innerHTML = `<span class="num">${index + 1}</span>${escapeHtml(item.question)}`;
    card.appendChild(question);

    // Answer options
    const optionsWrap = document.createElement("div");
    optionsWrap.className = "options";

    item.options.forEach(optionText => {
      const btn = document.createElement("button");
      btn.className = "option";
      btn.textContent = optionText;

      btn.addEventListener("click", () => {
        // The correct option is the one starting with the answer letter, e.g. "B) ..."
        const chosenLetter = optionText.trim().charAt(0).toUpperCase();
        const isCorrect = chosenLetter === item.answer;

        btn.classList.add(isCorrect ? "correct" : "wrong");

        // Lock all options and reveal the right one
        optionsWrap.querySelectorAll("button").forEach(other => {
          other.disabled = true;
          if (other.textContent.trim().charAt(0).toUpperCase() === item.answer) {
            other.classList.add("correct");
          }
        });

        explanation.classList.remove("hidden");
      });

      optionsWrap.appendChild(btn);
    });

    card.appendChild(optionsWrap);

    // Explanation stays hidden until the student answers
    const explanation = document.createElement("p");
    explanation.className = "explain hidden";
    explanation.textContent = `Answer ${item.answer}. ${item.explanation}`;
    card.appendChild(explanation);

    container.appendChild(card);
  });
}


/* =========================================================================
   3. EXPORT — POST /api/export, then trigger a browser download
   ========================================================================= */
async function downloadStudyDeck() {
  if (!currentResult) return;

  downloadBtn.disabled = true;
  downloadBtn.textContent = "Building file…";

  try {
    const response = await fetch(`${API_BASE}/api/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // Send back everything we already have — the backend just formats it
      body: JSON.stringify({
        topic:          currentResult.page_title || currentResult.topic,
        persona:        currentResult.persona,
        page_url:       currentResult.page_url,
        summary_points: currentResult.summary_points,
        vocabulary:     currentResult.vocabulary,
        metrics:        currentResult.metrics,
        related_topics: currentResult.related_topics,
        quiz:           currentResult.quiz,
      }),
    });

    if (!response.ok) throw new Error("Export failed.");

    const { filename, markdown } = await response.json();

    // Turn the text into a file and click an invisible link to save it
    const blob = new Blob([markdown], { type: "text/markdown" });
    const url  = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);   // free the memory again

  } catch (error) {
    showStatus(error.message, "error");
  } finally {
    downloadBtn.disabled = false;
    downloadBtn.textContent = "Download study deck (.md)";
  }
}


/* =========================================================================
   4. EVENT LISTENERS
   ========================================================================= */
researchBtn.addEventListener("click", runResearch);
downloadBtn.addEventListener("click", downloadStudyDeck);

// Pressing Enter in the topic box runs the search too
topicInput.addEventListener("keydown", event => {
  if (event.key === "Enter") runResearch();
});