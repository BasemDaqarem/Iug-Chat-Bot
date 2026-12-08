# Contributing to IUG Chatbot

Thank you for your interest in the project. Project-owned software is licensed under [MIT](LICENSE); see [licensing scope](LICENSING.md) and [release readiness](docs/OPEN_SOURCE_RELEASE.md). Please limit external contributions to non-sensitive issue reports and discussion until maintainers confirm readiness to accept external code.

## Before you start

Search existing issues and describe the problem, expected behavior, and a minimal reproduction. For large architectural changes, discuss the design and its trade-offs before implementation. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## Local development

Use Python 3.10+ and a disposable MongoDB database with synthetic records. Never connect development or evaluation tools to university production data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure local database and provider settings in the ignored `.env` file. Use your own test credentials, keep the service bound to localhost, and do not send personal data to AI providers. Start the application with:

```bash
python server.py
```

The local interface is at http://127.0.0.1:8000/app/. See [README.md](README.md) for the architecture and API overview. The deployment-oriented Docker Compose configuration uses host networking and expects separately configured dependencies; it is not a complete isolated development stack.

## Changes and validation

- Keep changes focused; explain the underlying problem and trade-offs.
- Preserve API contracts and enforce authorization before retrieval. Do not relax privacy rules to make a test pass.
- Use synthetic fixtures and mocked providers where possible. Avoid publishing user questions, private transcripts, access tokens or raw production traces.
- Add regression tests for changed behavior, especially role isolation, context handling and factual grounding.
- When a change affects retrieval, prompts or model routing, compare answer quality, latency and failure behavior using a reproducible, sanitized evaluation set. Live evaluation may incur provider costs.
- Run the available automated tests in the development checkout (`python -m pytest`, when the test suite and pytest are installed). If tests are absent from this public snapshot, state that limitation. Never report unexecuted checks as passing.
- Update affected documentation and example configuration.

## Review process

When contributions are opened, submit a focused pull request against the default branch with a summary, rationale, tests actually run, remaining limitations, and any migration or compatibility risks. Maintainers review correctness, security, maintainability and evidence before merging. Respect the [Code of Conduct](CODE_OF_CONDUCT.md).

Do not submit code or data you are not authorized to share. By submitting a code contribution once contributions are opened, you agree that you have the right to submit it and that it may be distributed under the project's MIT License, unless separately agreed in writing.
