<div align="center">

# IUG Chatbot

### Secure Arabic RAG assistant for the Islamic University of Gaza

**Hybrid retrieval · Role-based access · Semantic conversation memory · Structured university data · Production-minded security**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Data-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![RAG](https://img.shields.io/badge/RAG-Hybrid_Retrieval-6C63FF)](#architecture)
[![Tests](https://img.shields.io/badge/Automated_Tests-316-success)](#engineering-quality)
[![Security](https://img.shields.io/badge/Security-RBAC_%7C_JWT_%7C_Rate_Limits-critical)](#security-by-design)

[العربية](README.ar.md) · [Architecture](#architecture) · [Run locally](#run-locally) · [API](#api-surface)

</div>

---

## What this project solves

University information is spread across admission tables, regulations, announcements, student records, and role-restricted documents. A normal chatbot can retrieve the wrong source, mix permissions, or answer confidently without enough evidence.

**IUG Chatbot is designed around those failure modes.** It combines deterministic access control with hybrid retrieval and bounded LLM reasoning so that the model receives only the evidence and private context the current user is allowed to see.

> The goal is not just to make an LLM answer questions — it is to build a university assistant that is **grounded, permission-aware, testable, and deployable**.

---

## Engineering highlights

| Area | What is implemented |
| --- | --- |
| 🔎 **Hybrid retrieval** | Semantic embeddings + BM25 lexical search merged with RRF, with selective reranking and parent expansion |
| 🧠 **Semantic understanding** | Schema-validated planning/reconciliation layer for follow-ups, shorthand, entity binding, and multi-claim questions |
| 🔐 **Role isolation** | Guest / student / employee / admin access is filtered **before retrieval**, not left to prompt instructions |
| 👤 **Private context** | Student and employee personal data is injected only for its authenticated owner and is never placed in the RAG index |
| 💬 **Conversation memory** | Relevant recent turns are selected semantically instead of blindly replaying the full history |
| 📚 **Structured university data** | Admission cutoffs and other fact-sensitive records can be handled as structured evidence rather than lossy nearest-chunk search |
| 🛡️ **Hallucination control** | Evidence contracts, sufficiency checks, conflict handling, bounded repair, and conditional verification |
| ⚙️ **Admin workflows** | Upload, classify, publish, version, roll back, delete, audit, and manage role visibility |
| 🚦 **Production controls** | JWT auth, bcrypt, rate limits, privacy-safe caching, fail-closed secrets, uniform errors, and Render deployment |
| ✅ **Regression discipline** | 316 automated tests plus golden/live evaluation workflows |

---

## Architecture

```mermaid
flowchart LR
    U[User Question] --> A[Authentication + Role]
    A --> P[Privacy / Context Guard]
    P --> S[Semantic Understanding]
    S --> Q[Query Plan]
    Q --> R[Authorized Retrieval]
    R --> D[Dense Search]
    R --> B[BM25]
    D --> F[RRF + Selective Rerank]
    B --> F
    F --> E[Evidence Contract]
    E --> M[Relevant Conversation Memory]
    M --> L[LLM Answer Generation]
    L --> V[Conditional Verification / Repair]
    V --> O[Grounded Answer]

    A -. authenticated owner only .-> C[Private Student / Employee Context]
    C --> E
```

### Retrieval philosophy

The system separates **understanding**, **retrieval**, **evidence**, and **generation** rather than using the LLM as an unrestricted black box.

1. Determine user identity and role.
2. Resolve context and the meaning of the current turn.
3. Retrieve only from authorized sources.
4. Build explicit evidence for each claim.
5. Generate the answer from that evidence.
6. Verify or repair only when the answer shape requires it.

This keeps semantic failures from being hidden by later retrieval or generation patches.

---

## Security by design

Security is treated as architecture, not as a prompt instruction.

- **JWT authentication** with bcrypt password hashing.
- **RBAC** for guest, student, employee, and admin roles.
- **Pre-retrieval filtering** so unauthorized files never enter ranking.
- **Owner-only private context** for personal academic/employee data.
- **Rate limiting** for chat and login flows.
- **Privacy-safe caching** and no shared final-answer cache by default.
- **Fail-closed production secrets** and consistent HTTP error handling.
- **Audit trail** for administrative content operations.
- Personal records are explicitly excluded from the indexed knowledge base.

---

## Engineering quality

This project is built with regression and observability in mind rather than only manual demos.

- **316 automated tests**
- Golden evaluation workflow
- Live question evaluation batches
- Security review fixes incorporated into the implementation
- Timing breakdowns for retrieval, reranking, LLM components, external services, and local processing
- Deterministic fallbacks for semantic-planner/provider failures
- Bounded retry / repair behavior — no open-ended agent loops

---

## Tech stack

**Backend & API**  
Python · FastAPI · Pydantic · REST

**Data & Retrieval**  
MongoDB · Jina Embeddings · BM25 · RRF · semantic search · structured resolvers

**AI**  
OpenAI-compatible LLM providers · OpenRouter · semantic planning · RAG · verification/repair pipeline

**Security**  
JWT · bcrypt · RBAC · privacy guards · rate limiting · audit logging

**Delivery**  
Docker-friendly architecture · Render Blueprint · automated tests · Git/GitHub

---

## Project structure

```text
app/
├── api/                         # FastAPI routers, schemas, middleware, errors
├── auth.py / tokens.py / rbac.py
├── privacy.py / context_builder.py
├── retrieval.py / lexical.py   # Dense + BM25 + RRF retrieval
├── embeddings.py / index_store.py
├── conversation_frame.py       # Context and follow-up understanding
├── query_rewrite.py            # Deterministic query expansion
├── sessions.py                 # Semantic conversation memory
├── file_catalog.py             # Knowledge catalog, roles and versions
├── admissions.py               # Structured admission handling
├── audit.py                    # Administrative audit trail
├── llm.py                      # OpenAI-compatible provider client
└── config.py                   # Centralized configuration

frontend/                        # RTL user/admin/employee interfaces
eval/                            # Evaluation runner and regression assets
docs/                            # Improvement, test and design notes
render.yaml                      # Render Blueprint
```

---

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env
python server.py
```

Then open:

```text
User interface:  http://127.0.0.1:8000/app/
API docs:        http://127.0.0.1:8000/docs
Admin panel:     http://127.0.0.1:8000/app/admin.html
```

### Evaluation

```bash
PYTHONIOENCODING=utf-8 python eval/run_eval.py
```

> Never commit `.env` or production credentials. Production mode hides API docs and enforces stricter secret requirements.

---

## API surface

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness and service statistics |
| `POST /api/auth/login` | Authenticate and issue JWT |
| `GET /api/auth/me` | Resolve current identity/role |
| `POST /api/chat` | Authenticated assistant |
| `POST /api/chat/guest` | Stateless guest assistant |
| `POST /api/chat/student` | Student assistant with private academic context |
| `POST /api/chat/student/stream` | Streaming authenticated responses |
| `GET/DELETE /api/sessions/me/history` | Owner-only conversation history |
| `/api/admin/files/*` | Knowledge management, publishing and versions |
| `/api/admin/employees/*` | Employee account management |
| `GET /api/admin/audit` | Administrative audit log |

Errors use a consistent shape and proper HTTP status codes rather than returning `200` for failures.

---

## Deployment

The repository includes a `render.yaml` Blueprint. For a production deployment, configure MongoDB and provider credentials through environment variables, keep secrets out of Git, and use the Mongo-backed index/session configuration for ephemeral infrastructure.

---

## Contributing and licensing status

The project-owned software is available under the [MIT License](LICENSE). See [licensing scope](LICENSING.md) for third-party materials and data rights, and [release readiness](docs/OPEN_SOURCE_RELEASE.md) for outstanding release checks.

- [Contribution guidelines](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Code of conduct](CODE_OF_CONDUCT.md)

Please use synthetic data in development and report security concerns privately.

---

## What I learned building it

This project evolved far beyond a basic vector-search chatbot. The hardest work was making the system reliable across:

- ambiguous Arabic follow-ups,
- permission boundaries,
- multi-part questions,
- conflicting or time-sensitive university sources,
- retrieval sufficiency,
- answer instability,
- and performance trade-offs between deterministic logic and LLM reasoning.

The result is a practical example of how **backend engineering, information retrieval, security, testing, and applied AI** intersect in one production-oriented system.

---

<div align="center">

### Built by Basem Daqarem

Computer Engineer · Backend & AI · Networks & Information Security

[LinkedIn](https://ps.linkedin.com/in/basemdaqarem) · [GitHub](https://github.com/BasemDaqarem)

</div>
