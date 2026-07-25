# Study-Pressure and Data-Integrity Forge Report — IUG Chatbot

**Date:** 2026-07-17 · **Environment:** Fully local (local `.env` 20B key; the paid Render key was not used)

**One-line summary:** I tested 31 cases covering the UI, malicious inputs, ten questions, and five data-integrity pillars. Three real gaps were found, fixed, and verified live. Two remaining points require a product decision.

## 1. Data-Integrity Forge

Relationship map derived from the code: file catalog → content collections; version snapshots → catalog; vectors in Mongo/disk → collections; sessions → accounts; derived field: `latest_version` equals the highest snapshot.

| Pillar | Before | After the forge |
|---|---|---|
| Zero orphans | ⛔ 11 orphan sessions: seven guest sessions from before the guard fix and four old test sessions | ✅ Deleted; zero orphans across all relationships |
| Complete cascade deletion | ✅ Proved destructively: publish a temporary file, delete it, and confirm zero remnants in the collection, catalog, snapshots, disk vectors, or Mongo | ✅ |
| Truthful derived data | ⛔ 21 adopted files claimed “version 1” without a snapshot, so rollback would have failed | ✅ Seeded 21 snapshots from the live content using the system’s own shape and access policy |
| Versioning and rollback | ✅ One snapshot per version and rollback support already existed | ✅ Truthful for all files after seeding |
| Resilience to malformed documents | ✅ Published a document containing `None`, deep nesting, and repeated emoji; chunking and indexing succeeded | ✅ |

Additional proof: the guest-session guard was tested live. A guest question did not create a new session; the count stayed at 8.

Permanent tools are available under `أدوات/`:

- `سبر_الترابط.py`: read-only integrity probe.
- `سبر_تفجيري.py`: full destructive cycle against the local server; it cleans up after itself even on failure.

## 2. Self-Test Round

| Feature | Test | Result |
|---|---|---|
| Login page | Wrong credentials produced a generic message without exposing the cause or storing a session | ✅ |
| Correct login | Seeded demo student redirected to chat with the correct name and number | ✅ |
| Chat, streaming, and personal data | “What is my academic status and average?” returned “Excellent, 88.5%” from the seeded profile exactly | ✅ |
| Logout | Session cleared and user returned to the portal | ✅ |
| Browser console | Entire round | ✅ Zero errors |
| Malicious inputs (9) | Empty question, 6,000 characters, seven roles, a 9,000-character role, malformed JSON → 422; missing token → 401; fake file → unified 404; wrong login → generic 401 | ✅ 9/9 |
| Ten varied questions | Numbers, lists, entities, colloquial language, out-of-scope, aggregate, and memory follow-up questions | ✅ 10/10. Notably, “Is medicine included?” after a question about a 90% average was correctly rejected with reference to the 91% threshold for 2025–26. |

An environmental outage interrupted the first destructive cycle midway. Temporary remnants — an account, draft, and snapshot — were cleaned, and the cycle was rerun successfully. Two bugs in the inspection scripts themselves were also fixed: the segmented-disk filename pattern and working-directory handling. The system was healthy; the inspection code was wrong, and this was documented honestly.

## What Was Not Tested, and Why

- The complete admin and employee graphical interfaces button by button. Their API paths — upload, publish, delete, and permissions — were tested in this and earlier sessions, but no exhaustive GUI pass was performed that day.
- Rate-limit flooding to force HTTP 429, to avoid consuming the test provider quota.
- Streaming on Render, because using the Render key in testing was explicitly prohibited.

## Decisions Needed

1. ~~Answer out-of-scope questions from general knowledge~~ — **Resolved on 2026-07-17:** the product decision is that “the bot is the student’s friend,” so it may answer external questions politely. This is now a final decision documented in the architecture guide.
2. **Full database backups:** file snapshots cover knowledge files, but there is no periodic backup of the entire Mongo database, including accounts and sessions. The free Atlas plan does not provide this automatically. Basem should decide the production backup approach before the real launch.
