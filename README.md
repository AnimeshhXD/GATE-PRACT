# CS Mock Exam

A React/Vite and FastAPI study application that ingests user-provided, authorized GATE CS previous-year papers and the official GATE 2027 CS syllabus, computes a versioned pattern profile, and builds verified, non-repeating mock exams. It is an independent practice tool and does not use official logos or branding.

## Architecture

```text
frontend/                 React + Vite exam and analysis UI
backend/app/main.py       FastAPI endpoints and attempt lifecycle
backend/app/worker.py     Durable PostgreSQL-backed generation worker
backend/app/ingestion.py  PDF indexing, syllabus authority, profile snapshots
backend/app/extraction.py Text extraction, question splitting, review flags
backend/app/generator.py  Blueprint sampling, independent solver, no-repeat gate
backend/app/models.py     PostgreSQL schema, including pgvector embeddings
backend/app/domain.py     Blueprint, duplicate checks, scoring rules
backend/tests/            Focused extraction, blueprint, duplicate, and scoring tests
docker-compose.yml        PostgreSQL/pgvector, API, worker, and web services
```

PostgreSQL tables store source documents, syllabus topics, every extracted PYQ, generated questions, versioned profiles, attempts, responses, generation audit events, user preferences, and reported questions. Embeddings are 256-dimensional pgvector vectors. All existing questions are checked for normalized text hash, a number/name-normalized logic fingerprint, and cosine similarity before a generated question can be accepted.

## Run with Docker Compose

1. The default configuration uses the **Gemini API**. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey). The example config uses `gemini-3.5-flash-lite`, with `gemini-3.1-flash-lite` as a retry fallback. Keep `LLM_API_KEY` set to your Gemini key. `OPENAI_BASE_URL` is only the OpenAI-compatible API endpoint setting; it points to Google's Gemini service here, and does not mean an OpenAI key is used. Gemini's [free-tier terms and quotas](https://ai.google.dev/gemini-api/docs/pricing) can change; prompts and responses may be used to improve Google's products, so do not send private user data.
2. Copy `.env.example` to `.env` (PowerShell: `Copy-Item .env.example .env`), then set `LLM_API_KEY` to your Gemini key. Set `GATE_PYQ_DIR` to your authorized PYQ folder and `GATE_SYLLABUS_FILE` to your local syllabus PDF. Source PDFs are intentionally not committed; provide material you have the right to use. Replace `APP_PASSWORD` with a private, memorable passphrase (for example, several unrelated words joined with hyphens). Generate a separate `APP_TOKEN_SECRET` with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and keep it private. Never reuse your Gemini key as the app password or commit `.env`.
3. Start the stack with `docker compose up --build`.
4. Open `http://localhost:5173` and sign in with `APP_PASSWORD` only (no username). This is a single shared-access deployment: every signed-in session uses the same corpus, attempts, and review queue. Failed sign-ins are rate-limited. Click **Load subjects and topics** to ingest the mounted syllabus and PYQs, then review any flagged documents/questions before generating a mock. The API docs are at `http://localhost:8000/docs`.
   Hosted PDF page-image review requires durable uploaded/object storage, and generation can fail a slot if no candidate passes verification; incomplete exams are never exposed.

The `.env.example` defaults to Gemini with concurrency 1 to reduce free-tier rate-limit failures. You can raise `GENERATION_CONCURRENCY` for higher throughput if your Gemini quota allows it. Other supported choices:

- **Local Ollama:** install Ollama for Windows and download a model:

  ```powershell
  winget install Ollama.Ollama
  ollama pull qwen3:8b
  ```

  Leave Ollama running. In `.env`, set `LLM_PROVIDER=ollama` and `LLM_MODEL=qwen3:8b`; inference stays on your computer without a Gemini API key. The 8B model download is about 5.2 GB and needs additional system and GPU memory. For non-Docker API development, use `OLLAMA_BASE_URL=http://localhost:11434`.
- **OpenRouter:** set `LLM_PROVIDER=openai_compatible`, `OPENAI_BASE_URL=https://openrouter.ai/api/v1`, `LLM_API_KEY` to your OpenRouter key, and `LLM_MODEL` to a model ID that supports structured JSON output.

The first ingestion reads the source files mounted read-only from `GATE_PYQ_DIR` and `GATE_SYLLABUS_FILE`. Re-running ingestion is safe for unchanged document paths. The profile is versioned; inspect it in the Analysis page. The Review queue displays low-confidence/incomplete question parses and documents requiring OCR.

Mock generation is queued in PostgreSQL and processed by the separate `worker` service. The API returns `202 Accepted` immediately; the UI polls progress and can resume polling after a browser refresh. Verified questions and progress are committed slot by slot, so a restarted worker resumes at the last completed slot after its lease expires. This avoids holding a Render web request open for the many authoring, solving, and verification calls. Independent question author/solver pairs run with bounded concurrency (`GENERATION_CONCURRENCY`, default maximum 4; 1 in the local Gemini example and 3 in the Render Blueprint); database duplicate checks and progress commits remain serialized. Concurrency improves hosted-model throughput without reducing verification. It does not remove provider quota limits; one worker handles one mock job at a time. The queue limit and worker lease are configurable with `GENERATION_QUEUE_LIMIT` and `GENERATION_JOB_LEASE_SECONDS`.

## Local development

Run PostgreSQL with pgvector (or use the Compose `db` service), then:

```powershell
python -m pip install -r backend\requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

`DATABASE_URL`, source paths, provider settings, similarity threshold, recency decay, model names, CORS origins, and database pool settings are configurable through environment variables. Gemini is the default hosted provider and uses `LLM_API_KEY`; `LLM_FALLBACK_MODEL` is tried after transient/rate-limit failures. `LLM_PROVIDER=ollama` uses a local Ollama model with zero API cost. `EMBEDDING_PROVIDER=local_hash` is deterministic and requires no key; optional OpenAI-compatible embeddings use `OPENAI_API_KEY`. The application reuses pooled HTTP connections, and duplicate checks query PostgreSQL directly rather than transferring every stored embedding into Python.

## Render deployment

The root `render.yaml` defines a Render Postgres database, FastAPI web service, background generation worker, and static frontend. To deploy:

1. In Render, create a **Blueprint** from `AnimeshhXD/GATE-PRACT` and apply the repository's `render.yaml`. This creates `gate-cs-db`, `gate-cs-api`, `gate-cs-worker`, and `gate-cs-frontend`. Review the plan and current price before applying; Gemini's free API tier does not make the Render services free.
2. Set `LLM_API_KEY` to your Gemini key on **both** `gate-cs-api` and `gate-cs-worker` (both make model calls). Set `APP_PASSWORD` to a different private, memorable passphrase on `gate-cs-api`; it is the shared sign-in password for everyone. Set `APP_TOKEN_SECRET` on the API to a randomly generated secret (for example, `python -c "import secrets; print(secrets.token_urlsafe(48))"`). Never reuse the local password or Gemini key as the token secret. Keep all three values in Render's secret environment-variable settings, not in GitHub.
3. Wait for the database and all three services to finish deploying. Open the `gate-cs-frontend` URL and sign in with the `APP_PASSWORD` you set for the API. The frontend and API URLs are preconfigured in `render.yaml`; if you rename services or use a custom domain, update `CORS_ORIGINS` and `VITE_API_URL` to match.
4. The source PDFs and corpus are not included in GitHub or mounted in Render. For initial ingestion, follow the local-to-Render database import procedure below. The API health check includes a live database query, and Render's `postgres://`/`postgresql://` URLs are normalized to the installed psycopg driver.

The shared-password login is not per-user authentication: signed-in users share the same corpus, attempts, review queue, and daily job cap (`DAILY_GENERATION_JOB_CAP`, default 10). Local Ollama cannot be reached from Render; use Gemini there unless you provide a separately hosted, securely reachable Ollama endpoint. Never expose an unauthenticated Ollama endpoint to the public internet.

The Render database is separate from the local Compose volume. To populate it from the supplied files, temporarily allow your trusted client IP in the Render database's IP allow list, set `DATABASE_URL` in the local `.env` to its external connection string, then run `docker compose up --build api web` (not the worker) and ingest/review through the local UI; restore the private allow list and local `DATABASE_URL` afterward. Local Docker still mounts the PDFs, so source-page review works during this import. The hosted container does not contain those PDFs, so hosted source-page image review requires durable uploaded/object storage. Render services are internet reachable: use unique strong secrets, keep the shared password private, and review the daily job cap before exposing the app. Render service and database plans may incur charges; verify current pricing before applying the Blueprint.

## Ingestion and review

Text extracted by PyMuPDF is retained for question review. The Docker API image includes Tesseract and OCRs image-only or sparse question pages using multiple page-segmentation layouts, preferring readable question stems over label counts alone. Question-number metadata and common `Q.No.` labels are also recognized; OCR-corrupted mark-range endpoints are ignored when implausible, and parsed question-number coverage is checked before accepting a source. Pages that remain incomplete after OCR are marked for review and continue to block generation, rather than being silently treated as fully indexed. For local development, install Tesseract and the Python OCR dependencies or provide searchable PDFs. Unavailable official answers, missing marks, uncertain type/topic, and ambiguous visual content remain null or review flags rather than guessed data.

Only filename-matched CS paper PDFs are ingested (`CS2007.pdf`, `CS1-2021.pdf`, `CS12024.pdf`, etc.); books and general aptitude collections are not mistakenly treated as exam papers. The supplied syllabus is used for CS tags; the separate General Aptitude exam section is represented as its own exam component. Out-of-syllabus/unclassified PYQs remain in the database for review but are not eligible for profile-driven generation.

Question-range headings are excluded from question starts. Legacy PDFs are split at session headers and numbering resets, with GA/CS section labels retained per question. Gaps or repeated numbers within a session and section leave the source document review-required, so generation remains blocked until the corpus is reliably indexed.

The Review queue provides a page-by-page source workflow for unresolved PDFs. Inspect each rendered page, mark it reviewed, transcribe any question the parser missed, and verify the expected question-number ranges by session and section. A source is cleared only after every page is reviewed and every declared question has a readable indexed stem; transcriptions are added to the permanent no-repeat corpus with unknown answers and unclassified syllabus tags rather than inferred metadata. Completing a source refreshes the versioned pattern profile from the indexed PYQs.

## Generation and examination rules

- Full blueprint: GA 5x1 + 5x2 = 15 marks; CS 25x1 + 30x2 = 85 marks; Engineering Mathematics is fixed at 13 CS marks; total 65 questions, 100 marks, and 180 minutes.
- Subject/topic tests contain ten questions and run for 30 minutes.
- The model is not fine-tuned on PYQs. Generation uses the pretrained provider with the indexed corpus's aggregate pattern profile (topic/type/difficulty mix, recurring subject-topic combinations, distractor styles, and NAT formats); individual PYQ stems/options are never sent to the generator.
- Familiar exam formats may recur, but the model is instructed to change the requested target, scenario/data, and reasoning structure—not merely swap values or names. Exact normalized-text matches, logic fingerprints, and embedding similarity still reject repeats.
- A separately prompted solver receives only the stem and options, not the proposed answer or solution.
- Candidates must match the slot and syllabus, validate option keys or NAT answer ranges, agree with the independent solver, and pass all duplicate checks. Failed questions are audited and retried up to three times before another concept is selected; incomplete exams are never exposed.
- Normalized-text and logic-fingerprint checks use indexed PostgreSQL lookups; cosine similarity is computed in PostgreSQL against the complete stored embedding corpus.
- The exam API omits correct answers and solutions until the attempt is submitted. The server enforces elapsed time, autosaved responses, scoring, and auto-submit.
- `POST /api/attempts` enqueues generation and returns `202` with a job ID; poll `GET /api/generation-jobs/{job_id}` for progress and the completed attempt ID.
- MCQ errors score -1/3 for 1 mark and -2/3 for 2 marks. MSQ/NAT errors and unanswered questions score zero; there is no partial credit.

## Validation

Run backend tests:

```powershell
Set-Location backend
python -m pytest tests -q
```

Build the frontend:

```powershell
Set-Location frontend
npm ci
npm run build
```

Hosted generation cost is estimated from provider-reported token usage. `LLM_FREE_TIER=true` reports zero token cost for the configured Gemini Flash-Lite free tier; set it to `false` for paid use. Known paid rates include the configured Gemini models and `openai/gpt-4o-mini`/`openai/gpt-4.1-mini`; unknown OpenAI-compatible models use the `gpt-4o-mini` fallback estimate. Local Ollama inference reports zero API cost. The dashboard and `/api/analysis` report accepted/rejected questions, caught duplicates, and estimated cost.
