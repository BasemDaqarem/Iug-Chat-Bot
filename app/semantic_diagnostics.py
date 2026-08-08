"""Non-invasive diagnostics for semantic-vs-deterministic planner authority.

This module deliberately does NOT change retrieval or planning decisions.  It
wraps the semantic planner call used by ``app.chatbot`` and records safe views
of model/deterministic/effective planning plus the bounded conversation context
that was actually supplied to the semantic planner.