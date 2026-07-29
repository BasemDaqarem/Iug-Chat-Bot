# Implemented Changes

All changes below have been implemented and are covered by tests:

- Separated institution type from admission eligibility.
- Improved conversational references and prior-list scope handling.
- Anchored the registration stage in every claim query.
- Filtered evidence by the student's lifecycle stage.
- Excluded post-admission payment from application steps unless explicitly
  requested.
- Prevented unrequested exact resources and malformed links from reaching
  generation.
- Validated inferred success messages, interface states, and form fields.
- Added a fixed seed and limited generation to one repair attempt.
- Included diagnostic traces in rejected responses.

No final response is hard-coded. The LLM still generates every user-facing
answer from approved evidence.
