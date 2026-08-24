# Proposed and applied changes

1. Treat an explicit, self-contained current-turn eligibility-list intent as a
   deterministic contract. Do not let unrelated history or semantic-planner
   output demote it.
2. Keep the gate narrow: plural programme noun, admission intent, complete-list
   wording, an admission-cutoff claim, and a usable rate. Named scalar cutoff
   lookups remain scalar.
3. Bind constraint-changing follow-ups only to fresh, validated, protocol-valid
   eligibility result sets. Strip old members and force canonical recomputation.
   For text-only guest history, recover only the operation from the immediately
   preceding explicit eligibility-list question and still recompute every member.
4. Publish the recomputed structured state through an authoritative answer
   contract for both referenced and self-contained list turns.
5. Scope bounded repair by user intent: strict for a pure membership list;
   permissive for explicit exclusion requests and multi-part answers.
6. Keep vector generations immutable. No answer cache or exact-text canned reply
   is introduced.
7. Run the live matrix after the deterministic gates: repeated fresh sessions,
   conflicting unrelated histories, cold/warm caches, and a fresh server process.
