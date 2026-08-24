# IUG Chatbot — Islamic University of Gaza Assistant

**العربية: [README.ar.md](README.ar.md)**

An Arabic university assistant built on RAG (retrieval-augmented generation): it
reads the university's knowledge from MongoDB, searches it with hybrid retrieval
(Jina semantic embeddings + BM25 lexical), and answers through an OpenAI-compatible
LLM (currently OpenRouter) — with JWT authentication, roles
(guest / student / employee / admin) that isolate data structurally *before* it
ever reaches the model, and a full admin panel for content and permissions.

**Status**: 316 automated tests ✅ · golden eval passing ✅ · 99-question live
test · 9-point security review addressed · deployable on Render.

---

## Highlights

| Capability | How |
|---|---|
| **Answers only from university knowledge** | Hybrid retrieval (semantic + BM25 merged via RRF), generation constrained to retrieved chunks |
| **Roles & permissions** | guest/student/employee/admin — files are filtered **before** search; an "internal staff" file never even enters a student's ranking |
| **Student-data linking** | "My department head? My GPA? Field training?" answered from the student's own record and major automatically |
| **Semantic conversation memory** | Last 5 turns with stored embeddings; only relevant turns injected; "and for the master's?" understands its predecessor |
| **Guest follow-ups** | Guests have no server sessions (by design) — the browser carries the last 5 turns and sends them per request; nothing is stored |
| **Colloquial Arabic** | "كيف اجل الفصل" matches "تأجيل الدراسة" in the data |
| **Admission questions see the full cutoff table** | "Which majors accept my 81%?" is aggregative — the whole cutoffs file is sent, not just the nearest chunks |
| **Newest wins** | When two files conflict, the most recently updated file's version is preferred |
| **Hallucination control** | Procedural details come from chunks only; out-of-scope people/politics questions politely refused |
| **Admin panel** | JSON upload with instant publish, per-file classifications and roles, delete, versions & rollback, audit log |
| **Robustness** | Privacy-safe cache, rate limits, uniform errors, unique indexes, fail-closed secrets |

---

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env      # fill in the keys (see the environment table below)
python server.py          # → http://127.0.0.1:8000/app (UI) and /docs (API docs)
```

- Student UI: `http://127.0.0.1:8000/app/`
- Admin panel: `http://127.0.0.1:8000/app/admin.html` (requires an admin account)
- Employee portal: logging in with an employee ID routes to the employee UI

### Evaluation

```bash
PYTHONIOENCODING=utf-8 python eval/run_eval.py        # live golden eval (needs .env)
```

### Self-hosted Qdrant

Dense retrieval can migrate without changing source JSON, chunking, or the
legacy answer path: `VECTOR_BACKEND=shadow` compares exact scores silently,
then `VECTOR_BACKEND=qdrant` activates them with NumPy failover. See the
[university-server runbook](docs/QDRANT_UNIVERSITY_SERVER_AR.md).

> `PYTHONIOENCODING` is needed on Windows because of emoji in the output.

---

## Environment variables (.env)

| Key | Description | Notes |
|---|---|---|
| `MONGO_URI` | MongoDB Atlas connection string | **secret** |
| `MONGO_DB_NAME` / `UPLOADED_DB_NAME` | main DB / uploaded-files DB | `iug_chatbot` / `uploaded_files` |
| `CHAT_API_URL` / `CHAT_API_KEY` / `CHAT_API_MODEL` | chat provider (OpenAI-compatible) | OpenRouter, e.g. `openai/gpt-oss-120b` |
| `SEMANTIC_PLANNER_MODE` | `off` / `shadow` / `adaptive` / `assist` | `assist` applies the LLM plan; `shadow` records comparison only |
| `SEMANTIC_PLANNER_MODEL` | dedicated understanding/planning model | defaults to `openai/gpt-oss-120b` |
| `SEMANTIC_PLANNER_API_URL` / `_API_KEY` | optional dedicated planner provider | empty values inherit the chat provider credentials |
| `SEMANTIC_DIRECT_ANSWER_OUT_OF_SCOPE` | one-call answers for stable low-risk general questions | university, private, live, and high-stakes questions always fall back |
| `EMBED_API_URL` / `EMBED_API_KEY` / `EMBED_MODEL` | embeddings provider | Jina `jina-embeddings-v5-text-small`، 1024 بُعداً، بملفَي `retrieval.query` و`retrieval.passage` |
| `JWT_SECRET` | token signing | **secret, ≥32 chars** — production refuses to boot with a weak secret |
| `ADMIN_BOOTSTRAP_ID` / `_PASSWORD` / `_NAME` | first admin account (created at boot if missing) | remove after first login |
| `API_ENV` | `development` / `production` | production hides `/docs` and tightens security |
| `INDEX_BACKEND` | `disk` / `mongo` | `mongo` for deployment (Render's disk is ephemeral) |
| `SESSION_BACKEND` | `mongo` / `memory` | `mongo` by default |
| `ALLOW_PUBLIC_REGISTRATION` | `true` for trials | `false` once wired to the admission system |
| `LEGACY_UNCATALOGUED_FILES_PUBLIC` | expose files predating the catalog | `true` for trials; `false` after classifying them in the panel |
| `ADMISSION_TABLE_MAX_CHUNKS` | cap for sending the full cutoff table | 150 |
| `RATE_LIMIT_CHAT_PER_MIN` / `RATE_LIMIT_LOGIN_PER_MIN` | rate limits | 30 / 10 |
| `RAG_MAX_INFLIGHT` / `RAG_STREAM_QUEUE_MAXSIZE` | process-wide RAG admission / bounded stream buffer | 8 / 256 |
| `WHATSAPP_MAX_BODY_BYTES` | request limit enforced before webhook HMAC/JSON buffering | 262144 |
| `MEMORY_MIN_SIM` | conversation-memory relevance threshold | 0.45 |
| `API_CORS_ORIGINS` | CORS origins | empty when the UI is served by the same server |

---

## Deploying on Render

[`render.yaml`](render.yaml) is a ready Blueprint. Full steps:

1. **Push the repo to GitHub** (without `.env` — it is already in `.gitignore`).
2. In [MongoDB Atlas](https://cloud.mongodb.com): **Network Access ➜ Add IP ➜ `0.0.0.0/0`**
   (Render's free plan has no static IP — protection comes from the other layers:
   a strong Mongo user password + TLS).
3. In [Render](https://dashboard.render.com): **New ➜ Blueprint ➜** pick the repo —
   it reads `render.yaml` and creates the `iug-chatbot` service.
4. **Environment**: fill in the secrets marked `sync: false`
   (`MONGO_URI`, chat & embedding keys, `ADMIN_BOOTSTRAP_ID/PASSWORD`).
   `JWT_SECRET` is auto-generated by Render. Administrative authority always
   comes from a fresh Mongo account role; the legacy shared admin key is not used.
5. **Deploy** and wait for the build (~2–4 min). First boot builds/loads the
   vector index from Mongo.
6. Verify process liveness at `https://<service>.onrender.com/live`, then RAG readiness at `/ready` (`index_ready: true`), then try `/app`.
7. Log in with the bootstrap admin account ➜ **delete `ADMIN_BOOTSTRAP_PASSWORD`
   from the dashboard**.

**Free-plan notes**: the service sleeps after ~15 idle minutes (the first request
after sleep takes ~30–60 s) · 750 h/month · disk is ephemeral — which is why the
index and sessions live in Mongo. Every `git push` to `main` redeploys automatically.

---

## Main API endpoints

| Endpoint | Description |
|---|---|
| `GET /live` | process liveness only; independent of Mongo/RAG/providers |
| `GET /ready` | RAG/Mongo-governance readiness and safe stats; returns 503 when unavailable |
| `GET /health` | deprecated compatibility alias for `/ready` |
| `POST /api/auth/login` · `/register` · `GET /api/auth/me` | JWT auth (bcrypt) |
| `POST /api/chat` | authenticated chat (identity and role from the token) |
| `POST /api/chat/guest` | guest chat (public files only, IP rate limit; accepts optional browser-side `history`) |
| `POST /api/chat/guest/stream` | SSE token streaming for guests with the same browser-side history contract |
| `POST /api/chat/student` | student chat with their academic record merged in |
| `POST /api/chat/student/stream` | SSE token streaming for any authenticated role |
| `GET/DELETE /api/sessions/me/history` | the token owner's own history only |
| `GET /api/admin/files` · `POST` · `PATCH …/access` · `DELETE` | file management (admin) |
| `POST /api/admin/files/{id}/process` · `/publish` · `/rollback/{v}` | publish cycle & versions |
| `GET/POST/PATCH /api/admin/employees` | employee accounts |
| `GET /api/admin/audit` | audit log |
| `GET /api/cache/stats` · `POST /api/cache/clear` | cache monitoring (admin) |

All errors share one shape:
`{"success": false, "error": {code, message, details, timestamp, path}}`
with correct status codes (401/403/404/409/422/429/502/503) — never 200 on failure.

---

## A question's journey through the engine

```
student question
 ├─ privacy guard (asking about another student? → instant refusal, no LLM)
 ├─ ConversationFrame + deterministic query owner (zero extra LLM calls):
 │    "my department/college/training" ← + the student's major
 │    genuine follow-up ← inherits the previous topic (freshness-gated)
 │    same-turn pronoun ← stays isolated from unrelated history
 │    colloquial ← + the official term ("اجل" ← "تأجيل الدراسة")
 ├─ optional semantic planner: grounded entities + soft source hints only
 ├─ permission filtering: only the asker's role's files enter ranking (structural isolation)
 ├─ hybrid retrieval (semantic + BM25 via RRF), optional fail-open reranking
 │    admission intent → the full cutoffs table is included, not just top-K
 ├─ de-duplication + deterministic newest/admin resolution
 ├─ advisory Evidence Map reserves coverage; it never rejects an answer
 ├─ semantic memory: only relevant previous turns (stored vectors, safe fallback)
 └─ one LLM answer: temperature 0 + advisory integrity telemetry (no repair loop)
```

## Project layout

```
app/
├── config.py            ← all settings (the only place .env is read)
├── prompts.py           ← Arabic prompt templates (their text IS the bot's behavior)
├── db.py                ← unified MongoDB connection (two logical DBs)
├── chunking.py          ← documents → chunks (+ a "[ملف: name]" header)
├── text_norm.py / lexical.py / retrieval.py ← Arabic normalization + BM25 + RRF merge
├── embeddings.py / index_store.py ← Jina client + index persistence (disk/mongo)
├── query_rewrite.py     ← query expansion: self-reference / context / official terms
├── sessions.py          ← semantic conversation memory (5-turn FIFO with vectors)
├── cache.py / ratelimit.py ← privacy-safe TTL+LRU cache + rate limits
├── llm.py               ← chat client (retries + clear provider-named errors)
├── auth.py / tokens.py / rbac.py ← bcrypt + JWT + roles
├── privacy.py / context_builder.py ← privacy guard + per-role private context
├── file_catalog.py      ← file registry: classifications/roles/owner/versions/legacy adoption
├── admissions.py / audit.py ← structured admission answers + audit log
├── knowledge_base.py / uploaded_files.py / chatbot.py ← overall orchestration
└── api/                 ← FastAPI: schemas/deps/middleware/errors/routers
frontend/                ← lightweight RTL HTML/CSS/JS UIs:
                           index (login/register) · chat · admin · employee
eval/run_eval.py         ← golden eval (run it after any prompt change)
docs/                    ← improvement and test reports
```

## Developer rules

- Only `config.py` reads `.env` — no `os.getenv` anywhere else.
- The text of `prompts.py` is behavior, not detail: any edit ⇒ run
  `eval/run_eval.py` and compare.
- Editing `chunking.py` requires reindexing (the index fingerprint handles it
  automatically).
- Students'/employees' personal data is never indexed into RAG
  (`_ALWAYS_EXCLUDE_FROM_RAG`) — it reaches the model only as private context
  for its authenticated owner.
- Test accounts on the live DB: create them, then **delete them** (auth + session).

## stable-single-pass-rag-v6

This version plans one claim per request clause and retrieves reserved evidence through structured lookup, Dense+BM25+RRF, optional fail-open reranking, and parent expansion. Data de-duplication remains online. Unresolved global conflict discovery is an ingestion/offline-evaluation concern; online code applies only explicit administrator decisions or an unambiguous newest-source resolution.

A deterministic ConversationFrame owns history access and the standalone query. Same-turn Arabic references such as “المنح اللي بحصل عليها” cannot open old dialogue. The semantic planner may add bounded claims and soft source preferences, but textual entities must occur verbatim in the authorized user context and it cannot replace context mode, hard metadata filters, or the standalone query. `adaptive` is the recommended/default mode; provider failure falls back to the deterministic plan.

For a confidently outside-university, stable, low-risk general question, the same planner call may supply the final Arabic answer, so there is no second answer-generation call. A deterministic gate rejects university context, privacy/safety requests, live/current information, and medical/legal/financial/security shapes. Planner answer text is excluded from diagnostic logs.

The Evidence Map reports claim coverage and may trigger one bounded retrieval expansion, but it is explicitly advisory. University generation is exactly one LLM call. The old semantic verifier, semantic repair, answer-check repair, and conservative rescue are absent from the online path; high-precision integrity findings are recorded for offline regression without replacing or rejecting the first answer. Live university questions are reported as the latest dated information rather than asserted as current state.

No trusted-fact, admission, privacy, or final-answer-cache shortcut returns a Python-authored answer. University answers still use authorized evidence and final LLM wording; only the gated outside-domain route reuses the planner's own LLM text. Embedding caching remains enabled, while final-answer caching defaults to off (`LLM_ALWAYS_ANSWER=true`, `ANSWER_CACHE_ENABLED=false`).

The deployment-focused repository snapshot excludes automated test sources.
Run the maintained regression suite in the development or CI environment
before deploying a new application change.
