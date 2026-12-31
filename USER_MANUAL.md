# HDRS — Complete Step-by-Step User Manual

This manual walks you through running **HDRS (Hallucination Detection RAG System)** from scratch—starting the local LLM, configuring keys, booting the backend and UI, and testing **Phase 1 (RAG)**, **Phase 2 (Multi-Signal Detection)**, and **Phase 3 (Selective Mitigation)** end-to-end.

---

## 1. Prerequisites

Ensure the following are installed on your machine:
* **Python 3.10+** (this workspace uses `.venv` with Python 3.12)
* **Node.js 18+** and `npm` (for building/running the React frontend)
* **Ollama** ([ollama.com](https://ollama.com/)) — recommended for free, unlimited local LLM inference

---

## 2. Step 1 — Python Environment & Configuration (`.env`)

Open a terminal in the project root (`/Users/anuraglanjewar/Desktop/Directory/Projects/HDRS`):

```bash
# Activate the virtual environment
source .venv/bin/activate

# (First time only) Install dependencies if needed
pip install -r requirements.txt
```

Verify your `.env` file in the project root contains your desired provider and Phase 3 settings:

```env
# LLM Providers (Router cascade: Gemini -> Nemotron -> Ollama)
GOOGLE_API_KEY=your_google_api_key_here
NVIDIA_API_KEY=your_nvidia_or_openrouter_key_here
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# Phase 3 Selective Mitigation Thresholds (Optional — defaults shown)
MITIGATION_RISK_THRESHOLD=0.50
MITIGATION_EVIDENCE_THRESHOLD=0.45
MITIGATION_TOP_K=3
MITIGATION_ABSTAIN_TEXT=This detail could not be verified in the provided source.
```

> **Note:** If you want **100% local offline execution** without cloud quota limits, make sure Ollama is running (Step 2) and select `ollama` as the model or leave `GOOGLE_API_KEY` blank.

---

## 3. Step 2 — Start the Local Model (Ollama)

In a **dedicated terminal window**, start Ollama and verify `llama3.1:8b` is downloaded:

```bash
# 1. Start the Ollama server (keep this running, or run the Ollama desktop app)
ollama serve
```

In another terminal (or if the Ollama app is already running in the menu bar):

```bash
# 2. Pull the model (first time only, ~4.7 GB)
ollama pull llama3.1:8b

# 3. Verify the model is available locally
ollama list

# 4. Quick sanity test
ollama run llama3.1:8b "Say hello in one sentence."
```

---

## 4. Step 3 — Build & Start HDRS

You can run HDRS in **Production Mode** (single server) or **Development Mode** (live UI hot-reload).

### Option A: Single-Server Mode (Recommended for Testing & Demo)

```bash
# 1. Build the React frontend into static/
cd frontend
npm install
npm run build
cd ..

# 2. Activate Python venv and start FastAPI on port 8000
source .venv/bin/activate
uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser at: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

### Option B: Development Mode (With Vite Hot-Reload)

**Terminal 1 (Frontend):**
```bash
cd frontend
npm install
npm run dev
```

**Terminal 2 (Backend):**
```bash
source .venv/bin/activate
export HDRS_DEV_SERVER_URL=http://127.0.0.1:5173
uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (it automatically redirects to Vite on `5173`).

---

## 5. Step 4 — Verify System Health

Before uploading documents, verify that your vector store and LLM providers are connected:

1. In the app, click the **Control Center** tab (or visit `http://127.0.0.1:8000/api/status` in your browser).
2. Confirm:
   * `chromadb_available`: `true`
   * `ollama_available`: `true` *(if running Ollama locally)*
   * `gemini_api_key_configured` / `nemotron_api_key_configured`: `true` *(if configured)*

---

## 6. Step 5 — Test Phase 1 (Upload & Grounded RAG Chat)

1. Go to the **Workspace** tab.
2. Click **Add new source** (or drag and drop a `.pdf`, `.txt`, `.md`, or `.json` file).
   * Alternatively, switch to **Upload text** in the modal, enter a source name (e.g., `test_notes.txt`), paste text, and click **Ingest**.
3. Wait for the progress bar to reach `100%` (`completed`). Your document will appear in the **Library**.
4. Click your document card to open the **side-by-side Document Reader & Chat**.
5. Ask a factual question directly answered in your document (e.g., *"What is the main topic of this document?"*).
6. **Expected Result:**
   * The assistant replies using only retrieved chunks.
   * Matching passages are highlighted in the **Document Reader** on the right with cosine similarity scores.

---

## 7. Step 6 — Test Phase 2 (Sentence-Level Detection & Fusion)

Every answer in the chat automatically runs **Phase 2 Multi-Signal Detection**:

1. Look at the detection banner above any assistant answer:
   * **Green badge (`All Claims Grounded`):** All sentences scored `< 0.30`.
   * **Red badge (`X Hallucination Flagged`):** One or more sentences scored `>= 0.50`.
2. **Inspect Individual Sentences:**
   * Click any highlighted sentence in the answer to open the **Signal Inspection Card**.
   * You will see:
     * **Verdict** (`factual`, `uncertain`, `hallucinated`) & **Fused Risk %**
     * **Signal 1:** Token Entropy (`Model Uncertainty`)
     * **Signal 2:** Sampling Inconsistency (`1 − C`)
     * **Signal 3:** Grounding Risk (`1 − G`)
3. **Train / Inspect the Fusion Model:**
   * Go to the **Benchmark** tab → switch to the **Phase 2 Signals** sub-tab.
   * Click **Train Fusion Model** (requires `data/labeled_dataset.json` from a benchmark run) to view the learned Logistic Regression weights, comparison table (`Entropy` vs. `Consistency` vs. `Grounding` vs. `Fused`), and confusion matrix.

---

## 8. Step 7 — Test Phase 3 (Selective Mitigation)

1. In the **Workspace** chat box, confirm the **`Auto-Mitigate (Phase 3)`** checkbox at the bottom-left of the input bar is **checked**.
2. Ask a tricky or partially out-of-scope question—for example:
   * *"Summarize the main finding of this document, and also state its exact market price in USD in 2026."*
   *(The first part is in your document; the price is not.)*
3. **Expected Result:**
   * Safe sentences grounded in your document are **kept intact**.
   * Flagged sentences trigger targeted re-retrieval; if verified evidence exists, only that sentence is rewritten; if no evidence exists, it is replaced with `"This detail could not be verified in the provided source."`
   * A blue **`Phase 3 Mitigated: X rewritten • Y abstained`** banner appears above the answer.
   * Click **`Compare original`** on that banner to view **Original (Phase 1)** vs. **Mitigated (Phase 3)** side-by-side.
4. *(Optional)* Uncheck **`Auto-Mitigate (Phase 3)`** and ask the same question again to compare raw Phase 1+2 behavior against Phase 3.

---

## 9. Step 8 — Run the Full Benchmark & Get Final Results

1. Navigate to the **Benchmark** tab.
2. Select a **Source** from the Benchmark Library (or leave unselected to run on the **HaluEval QA dataset**).
3. Choose sample size (`10 — Quick`, `20 — Fast`, `50 — Standard`, or `100 — Detailed`).
4. **Compare Baseline vs. Phase 3:**
   * **Run 1 (Baseline):** Leave **`Phase 3 Mitigation`** unchecked → click **Run Evaluation** → approve sample preview → wait for completion.
   * **Run 2 (Mitigated):** Check **`Phase 3 Mitigation`** → click **Run Evaluation** → compare the resulting **Sentence Hallucination Rate (%)**, **Answer Hallucination Rate (%)**, **Abstention Rate (%)**, and **Average Latency (s)**.
5. Click **Download Report** to export the complete JSON report (`summary` + per-question `dataset`) for your thesis or presentation.

Saved artifacts are also persisted locally in `data/`:
* `data/benchmark_results.json` — summary metrics
* `data/labeled_dataset.json` — per-question and per-sentence evaluation records
* `data/fusion_model.json` & `data/fusion_metrics.json` — trained Phase 2 Logistic Regression weights & comparison table

---

## 10. Step 9 — Command-Line & Automated Verification

### Run All Automated Tests (42 Tests)
```bash
source .venv/bin/activate
PYTHONPATH=. .venv/bin/pytest tests/ -v
```

### Quick API Smoke Test via `curl` (while server is running on port 8000)
```bash
# 1. Check status
curl -s http://127.0.0.1:8000/api/status | python3 -m json.tool

# 2. Ask a question with Phase 3 Mitigation enabled
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the main topic of this document?",
    "top_k": 3,
    "model_name": "auto",
    "enable_mitigation": true
  }' | python3 -m json.tool
```

---

## 11. Troubleshooting

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `ollama_available: false` in `/api/status` | Ollama daemon is not running | Start `ollama serve` (or open the Ollama app) and verify `ollama list` shows `llama3.1:8b`. |
| `429 Quota exceeded` from Gemini | Free-tier Gemini RPM/RPD limit reached | System automatically falls back to Nemotron → Ollama. Ensure Ollama is running for unlimited local fallback. |
| `Port 8000 already in use` | Previous `uvicorn` process is still running | Run `lsof -ti:8000 \| xargs kill -9` and restart `uvicorn`. |
| Blank page at `127.0.0.1:8000` | Frontend not built or Vite dev server not running | Run `cd frontend && npm run build` (for Option A) or start `npm run dev` (for Option B). |
| `No indexed text found` on benchmark | Source has no chunks in ChromaDB | Re-upload the document in **Workspace** and confirm `chunks_count > 0`. |
