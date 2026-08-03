# DS RPC 01 — FinSolve Internal RAG Chatbot (RBAC)

Internal knowledge assistant for FinSolve Technologies with role-based access control, retrieval-augmented generation, and evaluation tooling. Built with FastAPI + Next.js, Chroma vector storage, and OpenAI models through LangChain.

## Highlights
- Role-based access control (RBAC) across engineering, finance, HR, marketing, and general content
- RAG pipeline with configurable chunking, hybrid retrieval (vector + BM25), and citations
- Dockerized backend + Next.js frontend and local dev scripts

## Architecture
- **Backend**: FastAPI service serving an authenticated `/chat` endpoint (CORS-enabled for the browser UI)
- **Frontend**: Next.js + TypeScript app in `web/`
- **Legacy**: Streamlit prototype under `frontend/` (local use only; not the primary compose service)
- **Retrieval**: Chroma vector store + optional BM25 (hybrid)
- **LLM/Embeddings**: OpenAI via LangChain
- **Data**: Role-scoped markdown + CSV sources under `resources/data`

## Repository layout
- `app/` — FastAPI app, RAG service, and configuration
- `web/` — Next.js + TypeScript UI (primary frontend)
- `frontend/` — Legacy Streamlit prototype
- `resources/data/` — Source documents, organized by role
- `chroma_db/` — Canonical production Chroma database
- `evals/` — Evaluation datasets
- `app/scripts/` — Ingestion and evaluation scripts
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
JWT_SECRET_KEY=replace_with_a_long_random_secret
AUTH_USERS_JSON=[{"username":"Tony","password_hash":"<bcrypt-hash>","role":"engineering"}]
```

Optional / frontend-related:
- `CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000` — browser origins allowed to call the API
- `NEXT_PUBLIC_API_URL=http://localhost:8000` — URL the **browser** uses to reach the API (not a Docker-internal hostname)
- `JWT_ALGORITHM=HS256`
- `ACCESS_TOKEN_EXPIRE_MINUTES=30`
- `BACKEND_URL=http://localhost:8000` — legacy Streamlit UI only

### 3) Ingest docs (build the vector DB)
```bash
python app/scripts/ingest_docs.py
```
This rebuilds the production database under `chroma_db/`.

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

#### Legacy Streamlit (optional)
```bash
streamlit run frontend/app.py
```
Open at `http://localhost:8501`.

## API endpoints
- `POST /login` — exchange Basic credentials for a JWT
- `GET /health` — liveness
- `GET /ready` — readiness (API key + vector store)
- `GET /test` — authenticated bearer-token check
- `POST /chat` — authenticated role-aware RAG response

## Configuration
Production RAG defaults live in `app/config/rag_config.py`:
- `llm_model`, `embedding_model`, `temperature`
- `chunk_size`, `chunk_overlap`, `top_k`
- `hybrid_weight`

## Docker
Build and run backend + Next.js frontend:
```bash
docker compose up --build
```
- Backend: `http://localhost:8000`
- Frontend (Next.js): `http://localhost:3000`

`NEXT_PUBLIC_API_URL` must be the URL the **browser** uses to reach the API (typically `http://localhost:8000` when ports are published to the host). Do **not** set it to `http://backend:8000` — that hostname only resolves inside the Docker network.

The Next.js image expects `output: 'standalone'` in `web/next.config` (see `web/Dockerfile`).

Legacy Streamlit remains available via `Dockerfile_ui` / `frontend/`; a commented `streamlit` service is in `docker-compose.yml` if you need it on port 8501.

## Notes
- Local and container deployments both use the canonical `chroma_db/` database.
- The RAG prompt and RBAC filtering are implemented in `app/services/rag_service.py`.
