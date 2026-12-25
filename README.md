# DS RPC 01 — FinSolve Internal RAG Chatbot (RBAC)

Internal knowledge assistant for FinSolve Technologies with role-based access control, retrieval-augmented generation, and evaluation tooling. Built with FastAPI + Next.js, Postgres with pgvector, and OpenAI models through LangChain.

## Highlights
- Role-based access control (RBAC) across engineering, finance, HR, marketing, and general content
- RAG pipeline with configurable chunking, hybrid retrieval (vector + BM25), and citations
- Dockerized backend + Next.js frontend and local dev scripts

## Architecture
- **Backend**: FastAPI service serving an authenticated `/chat` endpoint (CORS-enabled for the browser UI)
- **Frontend**: Next.js + TypeScript app in `web/`
- **Database**: one Postgres holds the document passages with their embeddings (pgvector) and the `employees` table
- **Retrieval**: search by meaning (pgvector) + by keyword (BM25), only in the passages the user's role may read
- **HR questions**: the AI writes SQL, which runs as a database login that can only read `employees`
- **LLM/Embeddings**: OpenAI via LangChain
- **Data**: Role-scoped markdown + CSV sources under `resources/data`

## Repository layout
- `app/` — FastAPI app, RAG service, and configuration
- `web/` — Next.js + TypeScript UI
- `resources/data/` — Source documents, organized by role
- `tests/` — Tests that run on every pull request
- `evals/` — The golden dataset, the checks and the command that runs them
- `app/scripts/` — Ingestion and dataset generation scripts
- `results/` — Evaluation outputs

## Quickstart (local)

### 1) Create a virtual env and install deps
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Configure environment
Copy `.env.example` to `.env` at the repo root and fill in values:
```bash
cp .env.example .env
```

Required:
```bash
OPENAI_API_KEY=your_api_key_here
POSTGRES_PASSWORD=choose_a_password
HR_READER_PASSWORD=choose_another_password
JWT_SECRET_KEY=replace_with_a_long_random_secret
AUTH_USERS_JSON=[{"username":"Tony","password_hash":"<bcrypt-hash>","role":"engineering"}]
```

Optional / frontend-related:
- `CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000` — browser origins allowed to call the API
- `NEXT_PUBLIC_API_URL=http://localhost:8000` — URL the **browser** uses to reach the API (not a Docker-internal hostname)
- `POSTGRES_HOST=localhost`, `POSTGRES_PORT=5432`, `POSTGRES_USER=postgres`, `POSTGRES_DB=finsolve` — change these if Postgres runs somewhere else
- `JWT_ALGORITHM=HS256`
- `ACCESS_TOKEN_EXPIRE_MINUTES=30`
- `LANGFUSE_*` — see [Tracing](#tracing)

### 3) Start Postgres and load the data
With Docker running:
```bash
docker compose up -d --wait db
python app/scripts/ingest_docs.py
```
The script creates the tables and fills them from `resources/data`. Run it again whenever a file there changes; a running backend uses the new data right away.

### 4) Start the backend
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5) Start the frontend (Next.js)
```bash
cd web
npm install
npm run dev
```

Open the UI at `http://localhost:3000`. The app should call the API at `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).

## Tests
```bash
pip install pytest
pytest tests
```
Postgres has to be running. The tests fill a database of their own (`finsolve_test`), so your data stays as it is.

GitHub runs these on every pull request (`.github/workflows/tests.yml`). They check that the app starts, that login and tokens work, that unsafe SQL is refused, that each role reaches only its own data, and that ratings are saved on the right question. They need no OpenAI key.

## Evaluation
```bash
python evals/run_evals.py             # quick: about 280 AI calls
python evals/run_evals.py --part hr   # one part: router, hr, follow-ups, access, judge or documents
python evals/run_evals.py --full      # every document question: about 1,420 AI calls
```
This writes `results/eval_report.md` (the scores and every miss) and `results/eval_results.csv` (every answer). A run with `--part` or `--full` gets its own files.

- `evals/golden_dataset.csv` — every question, and what the app should do with it
- `evals/checks.py` — how each kind of answer is checked
- `evals/run_evals.py` — runs the checks and writes the report

To add a test, add a row to the dataset. This one is a complete test:

| part | question | facts | run |
|---|---|---|---|
| hr | How many people work in QA? | 7 | quick |

The top of `run_evals.py` explains every column.

## Tracing
Each chat question can be saved to [Langfuse](https://langfuse.com) as a trace: the rewrite, the router's choice, the passages or SQL rows it found, and the answer, with time, tokens and cost. To turn it on, add your project's keys to `.env` and restart the backend:
```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com   # or https://cloud.langfuse.com for an EU account
```
With tracing on, the web app shows a thumbs up and a thumbs down under each answer. A click is saved on that question's trace as a score named `user-feedback`: true for up, false for down, with the reason as its comment. To find the bad answers, filter the traces by that score. Only the person who asked can rate an answer, and a new click replaces the old one.

Without the keys, nothing is saved and the buttons stay hidden. Evals are never traced. The code is in `app/utils/tracing.py`.

## API endpoints
- `POST /login` — exchange Basic credentials for a JWT
- `GET /health` — liveness
- `GET /ready` — readiness (API key + data in Postgres)
- `GET /test` — authenticated bearer-token check
- `POST /chat` — authenticated role-aware RAG response (JSON)
- `POST /chat/stream` — same chat flow over SSE (`token` / `sources` / `done` / `error`)
- `POST /feedback` — rate an answer, with the `feedback_token` that came with it

## Configuration
Production RAG defaults live in `app/config/rag_config.py`:
- `llm_model`, `embedding_model`, `temperature`
- `chunk_size`, `chunk_overlap`, `top_k`
- `hybrid_weight`

## Docker
Build and run Postgres, the backend and the Next.js frontend. Load the data first (step 3 above):
```bash
docker compose up --build
```
- Backend: `http://localhost:8000`
- Frontend (Next.js): `http://localhost:3000`

`NEXT_PUBLIC_API_URL` must be the URL the **browser** uses to reach the API (typically `http://localhost:8000` when ports are published to the host). Do **not** set it to `http://backend:8000` — that hostname only resolves inside the Docker network.

The Next.js image expects `output: 'standalone'` in `web/next.config` (see `web/Dockerfile`).

## Notes
- `docker compose down` keeps the data. `docker compose down -v` deletes it.
- Postgres takes its password from `.env` only the first time it starts. To change it later, delete the data and load it again.
- The RAG prompt and RBAC filtering are implemented in `app/services/rag_service.py`.
