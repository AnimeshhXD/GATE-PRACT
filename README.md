# CS Mock Exam

A web application for indexing GATE CS previous-year question papers, reviewing extracted material, analyzing question patterns, and generating practice tests. The project uses an LLM API for question authoring and independent solving; PYQs inform aggregate exam-pattern statistics, not model fine-tuning.

## Project status

The application has been run locally with Docker Compose. The backend test suite (78 tests), frontend production build, and Compose configuration have been validated. A 10-question Algorithms subject test was generated locally; a complete 65-question mock has not been reported as completed. The Render configuration is present in the repository, but this project has not been deployed to Render.

## Technology

- **Frontend:** React 19, TypeScript, Vite 6, CSS
- **API and worker:** Python 3.11, FastAPI, Pydantic Settings, SQLAlchemy
- **Database:** PostgreSQL 16 with pgvector; Docker Compose uses the pgvector PostgreSQL image
- **Question extraction:** PyMuPDF, with Tesseract OCR in the backend Docker image
- **LLM:** Gemini through its OpenAI-compatible chat-completions API; provider endpoint, model, fallback, and API key are configurable with environment variables. Ollama is also supported by the code.
- **Local similarity vectors:** deterministic 256-dimensional token hash vectors; no external embedding service is used by the default `local_hash` configuration.
- **Local orchestration:** Docker Compose services for PostgreSQL, API, generation worker, and web frontend

## Implemented workflow

1. **Ingest documents.** The API reads a syllabus PDF and CS paper PDFs from configured local paths. The ingestion code extracts PDF text, parses syllabus topics and question records, and stores the source document and extracted question metadata in PostgreSQL. Documents or questions that cannot be reliably indexed are flagged for review rather than silently treated as complete.
2. **Review and analyze.** The app exposes document/question review and an analysis view. The versioned profile summarizes syllabus-eligible questions: topic weightage, question type/marks, difficulty, skill, recurring subject-topic combinations, recorded distractor/trap labels, and NAT answer formats. More recent years receive greater weight using a configurable decay factor.
3. **Build a test.** The code supports a full-exam blueprint and subject/topic tests. The full blueprint validator checks 65 questions and 100 marks (GA: 5 one-mark and 5 two-mark questions; CS: 25 one-mark and 30 two-mark questions). The implementation assigns Engineering Mathematics 13 CS marks in the full blueprint. Subject/topic tests use 10 questions.
4. **Generate and check candidates.** The configured model produces structured question data. A separately prompted solver is given the candidate question without its proposed answer. The application checks question metadata against the selected slot, verifies answer structure, applies duplicate checks, and runs its supported deterministic execution checks where applicable. Candidates that fail checks are rejected and generation retries; a job that cannot complete is reported as failed rather than returned as a completed exam.
5. **Take and review a test.** The frontend includes sign-in, dashboard, instructions, exam, results, solutions, analysis, and ingestion review screens. Attempts and responses are stored in PostgreSQL. The API withholds answers and solutions during an in-progress attempt and returns them after submission.

## Question pattern and originality methods

- **No fine-tuning:** the generation prompt uses aggregated profile statistics. Individual indexed PYQ stems and options are not supplied as generation examples.
- **Normalized text hash:** normalized stem-and-option text is hashed and checked against stored questions.
- **Logic fingerprint:** a fingerprint combines topic, inferred solution method, normalized scenario structure, and the question's asked-for target. The fingerprint is intended to identify repeated reasoning patterns despite superficial value/name changes.
- **Similarity check:** token-hash vectors are compared with pgvector cosine distance. The generator examines up to 25 nearest stored questions and applies the configured threshold; highly similar questions are rejected when their asked-for targets match.
- **Independent solver:** a separate model call solves the question without seeing the proposed answer or solution.
- **Execution checks:** the verifier includes bounded evaluation for arithmetic/boolean expressions, a restricted Python subset, read-only SQLite `SELECT` queries with constrained setup statements, and finite-automaton simulations. These checks cover only their supported representations; they do not prove every generated question correct.

These safeguards reduce repeat and answer errors; they do not guarantee that every generated question is error-free. Review generated content and reported issues before relying on it for assessment.

## Run locally

Requirements: Docker Desktop with Docker Compose, source PDFs you are authorized to use, and a Gemini API key.

1. Copy the example environment file and edit it:

   ```powershell
   Copy-Item .env.example .env
   ```

2. In `.env`, set `LLM_API_KEY` to your Gemini API key, `GATE_PYQ_DIR` to the directory containing your CS papers, and `GATE_SYLLABUS_FILE` to the syllabus PDF path. Set a private `APP_PASSWORD` and a separate random `APP_TOKEN_SECRET` (at least 32 bytes). Do not commit `.env` or share these secrets.
3. Start the services:

   ```powershell
   docker compose up --build
   ```

4. Open `http://localhost:5173`, sign in with `APP_PASSWORD`, and use **Load subjects and topics**. Review flagged documents/questions before starting a test. The API health endpoint is `http://localhost:8000/api/health`; interactive API documentation is at `http://localhost:8000/docs`.

The checked-in defaults select Gemini via `LLM_PROVIDER=openai_compatible`, `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`, and the configured Gemini model IDs. `OPENAI_BASE_URL` names the compatible API endpoint; it does not mean an OpenAI API key is required. The API key is read from `LLM_API_KEY`. The local Compose default concurrency is 1. Check Gemini's current model availability and quotas in AI Studio.

## Configuration

The main settings are provided through environment variables:

| Setting | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `openai_compatible` for Gemini or another compatible endpoint; `ollama` for Ollama |
| `OPENAI_BASE_URL` | Compatible chat API base URL |
| `LLM_API_KEY` | API key for the configured compatible LLM provider |
| `LLM_MODEL`, `LLM_FALLBACK_MODEL` | Primary model and optional retry fallback |
| `GENERATION_CONCURRENCY` | Bounded parallel candidate work; keep within provider quotas |
| `APP_PASSWORD`, `APP_TOKEN_SECRET` | Shared-password sign-in and signed access tokens |
| `DAILY_GENERATION_JOB_CAP` | Global persisted daily generation-job limit |
| `GATE_PYQ_DIR`, `GATE_SYLLABUS_FILE` | Local source directory and syllabus PDF paths for Compose |
| `SIMILARITY_THRESHOLD` | Cosine-similarity threshold used by duplicate checks |

The application currently provides one shared password, not separate user accounts or per-user data isolation. Signed-in sessions share attempts, corpus, review queue, and the global generation quota.

## Tests and build

From the repository root:

```powershell
Set-Location backend
python -m pytest tests -q

Set-Location ..\frontend
npm ci
npm run build
```

The backend tests cover authentication, extraction, profile/domain logic, generation queue/resume behavior, duplicate checks, providers, and verification.

## Hosting configuration and limitations

`render.yaml` defines Render resources for a PostgreSQL database, API service, background generation worker, and static frontend. It configures Gemini-compatible endpoint/model values and expects secrets to be entered in Render. The file is a deployment configuration, not evidence that the services have been deployed or verified online.

The source PDFs are not included in this repository and are not mounted by the Render configuration. A hosted database therefore needs to be populated with authorized source material before profile-based generation can use it. The local Compose workflow mounts PDFs from the machine. Hosted source-page image review also needs a durable way to provide source files; the current Render definition does not configure object storage.

Review current Render and Gemini pricing, service limits, and model quotas before deployment. The configured shared-password authentication is appropriate only where its shared access model is acceptable.

## Repository layout

```text
backend/app/       FastAPI API, ingestion, profile, generation, verification, worker
backend/tests/     Backend unit and integration-oriented tests
frontend/src/      React application and UI
docker-compose.yml Local PostgreSQL, API, worker, and frontend services
render.yaml        Render deployment resource definition
.env.example       Example local configuration (contains placeholders only)
```
