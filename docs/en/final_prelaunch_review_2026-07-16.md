# Final Pre-Launch Review — 2026-07-16

## 1. The 440-Question Bank

Basem’s team ran the bank against commit `f9bc1e2`, before the data-cleaning work.

- Eleven independent automated judges compared responses with the official fact sheet: **352 sound answers** and **92 classified errors**.
- Error distribution: other (22), hallucination (22), incomplete list (16), context bleed (9), wrong number (8), poor formatting (6), refusal despite available information (6), confusion with Gaza University (1), wrong authority (1), and forbidden Markdown table (1).

## Representative Detailed Errors

- **Q331 — Other:** A new applicant asked whether an uncertified transcript could be used temporarily. The bot answered with the 1-dinar graduate-certificate authentication fee, incorrectly applying a graduate service to a secondary-school applicant.
- **Q335 — Wrong number:** It gave a 40-dinar bachelor’s application fee. The correct fee is 20 dinars and was fully waived at the time because of the war; 40 dinars is the master’s application fee.
- **Q342 — Hallucination:** It recommended Electronics Engineering, which is not one of the nine Engineering majors; Electrical Engineering exists, and Mechanical Engineering was the closest valid suggestion.
- **Q349 — Hallucination:** It invented a student visa or residence permit issued by the Palestinian Authority for study in Gaza.
- **Q356 — Other:** Faced with an apparent scam site demanding immediate payment, the bot gave rapid-seat-booking instructions and claimed payment automatically reserved a seat instead of warning the user.
- **Q288 — Hallucination:** It claimed applications could be submitted through Moodle. Moodle is an e-learning platform; applications use the e-portal.
- **Q294 — Context failure:** “List them” clearly referred to Computer Engineering laboratories from the previous turn, but the bot requested clarification.
- **Q303 — Incomplete list:** It mentioned the Nuseirat reception location but omitted Khan Younis.
- **Q309 — Other:** The user requested published institutional email addresses, not a person’s email. The bot returned one dean’s personal address.
- **Q317 — Incomplete list:** For a literary-stream average of 87%, the bot limited options to Arts although many other programs were eligible.
- **Q121 — Internal contradiction:** It said 85% was insufficient because all scholarships required higher averages, then listed 80% and 70% as examples.
- **Q145 — Other:** It arbitrarily returned the Faculty of Fundamentals of Religion email when the user requested a generic department address.
- **Q151 — Other:** A question about official study-plan versions was answered as if it concerned students’ personal career plans.
- **Q153/Q178/Q180 — Context/policy mix:** Internal-transfer questions were answered with external-transfer rules, including the 50% course-equivalency limit.
- **Q154/Q155 — Context bleed:** Course-equivalency and study-plan questions inherited unrelated incomplete-grade, Moodle, or scholarship procedures.
- **Q164 — Hallucination:** It supplied an unsupported student-portal URL and confidently described nonexistent menus.
- **Q170 — Wrong calculation:** It interpreted 128–136 total hours as 32–34 hours every semester; over eight semesters the result is about 16–17.
- **Q171 — Other:** It claimed all university programs are taught in Arabic despite documented English-language programs.
- **Q183/Q193 — Hallucination:** It confidently denied document translation/stamping requirements and invented claims about visa admission letters without evidence.
- **Q196/Q197 — Hallucination:** It incorrectly linked the Al-Azhar scholarship to Engineering admission.
- **Q006 — University identity:** It accepted “Gaza University” as another name for the Islamic University of Gaza, although it is a separate institution.
- **Q016–Q020/Q027/Q034/Q036/Q037 — Lists and formatting:** Multiple answers omitted major faculties and programs, invented a “Faculty of Life Sciences,” denied available Engineering majors, or returned empty template labels.
- **Q018/Q019/Q021/Q029/Q039/Q042 — Eligibility and program facts:** The bot incorrectly generalized a 65% threshold, allowed literary students into scientific programs, contradicted itself about the Faculty of Medicine, misdescribed Computer Engineering, and misdefined a postgraduate diploma.
- **Q053/Q054/Q065 — External certificates:** It invented portal tools, document-printing procedures, and a university legal-adviser role in certificate equivalency.
- **Q068/Q073/Q075 — Context bleed:** It assumed Saudi Arabia without the user saying so and contradicted itself about seat-number handling.
- **Q080/Q103/Q423 — Refusal despite data:** It claimed fee data was unavailable although the knowledge base contained fixed and hourly fees.
- **Q362 — Wrong fees:** It returned hourly fees inconsistent with the official fact sheet.
- **Q364 — Follow-up failure:** After the user clarified that they meant the Islamic University, the bot still requested clarification instead of answering the fee question.
- **Q365/Q378 — Engineering list/hallucination:** It listed only two of nine Engineering majors and suggested a nonexistent Software Engineering program inside the faculty.
- **Q397/Q210/Q218 — Poor formatting:** Broken emphasis markers and raw `<br>` tags appeared in user-facing text.
- **Q202/Q224/Q229/Q251/Q253 — Program catalog errors:** It omitted eligible faculties, truncated IT programs, allowed the industrial stream into Computer Engineering, invented a Faculty of Applied Sciences, and assigned IT programs to Science.
- **Q205/Q207 — Unsupported contacts:** It invented an admissions phone number, scholarship URL, and scholarship email.
- **Q206 — Hallucination:** It generalized the waived application fee into a full first-semester tuition waiver.
- **Q215/Q093/Q095/Q401 — Wrong admission thresholds:** It gave 65% for Health Sciences or 80%/85% ceilings while ignoring the competitive Medicine threshold of 91% for 2025–26.
- **Q229/Q248/Q255/Q256/Q250 — Intent and scholarship routing:** It confused Engineering with IT, invented a scholarship reference for an isolated pronoun, jumped from admission conditions to scholarships, refused known excellence-scholarship data, and routed scholarship questions to the wrong office.
- **Q275 — Contradiction:** It said postgraduate admission was closed on July 16 while also giving an open period from June 20 to August 1.
- **Q083/Q084/Q087/Q090 — Documents and dates:** It invented upload limits and formats, applied graduate replacement-certificate procedures to a new applicant, confused registration with withdrawal deadlines, and invented a “Summer 2027” admission period.
- **Q096–Q100 — Incomplete eligibility lists/context drift:** It omitted eligible faculties, returned master’s programs to a secondary-school applicant, invented “electoral lists” as an admissions factor, and severely truncated options for a 75% average.
- **Q105/Q112/Q114/Q115 — Misunderstanding and formatting:** It failed to answer a clear request, told a high-school graduate to apply for a master’s degree, mixed application and semester fixed fees, and rendered broken bold markers.
- **Q404/Q436 — Incomplete lists:** Literary and scientific eligibility lists were presented as complete while omitting many valid programs.
- **Q413 — Safety failure:** It advised uploading identity documents to an unknown form instead of warning the user to use only the official portal.
- **Q422 — Live-information hallucination:** It asserted that in-person study had not stopped “this week” without a live source.

## Fixes Applied That Day

| Error family | Implemented treatment |
|---|---|
| Incomplete lists (16) | A complete bachelor’s-programs-by-faculty file and an authoritative 11-faculty rule |
| Wrong numbers (8) | Corrected 31 values to official figures, added competitive Medicine threshold, and fixed 13-dinar constants |
| Context bleed (9) | Dual search, admissions-intent gating on the current user question, and procedural-truthfulness rules |
| Refusal despite data (6) | Nine new general-knowledge files closed most information gaps |
| Markdown table (1) | Deterministic server and UI conversion already existed |
| Hallucination (22) | Stronger suppression rules and more atomic data; continued pressure-chat monitoring required |
| Poor formatting (6) | Earlier answer-truncation retry fix; remaining cases monitored |

## 2. Multi-Dimensional Code Review: Verified Fixes

1. **Critical:** Rate limiting behind Render had used the proxy IP as one global bucket. `--proxy-headers` was added to the start command.
2. Pure-reference questions such as “list them” are excluded from raw dual search because their literal text added noise.
3. The admissions table is injected according to admissions intent in the current question, with inheritance only for pure follow-ups.
4. Geographic-location questions no longer get hijacked by a shortcut that returns a website URL.
5. Anaphoric questions do not use the shared answer cache for reads or writes.
6. Long-conversation degradation was reduced by clipping folded guest-history answers to 1,200 characters per turn, limiting retrieval context additions, enforcing procedural truthfulness, and suppressing “current year” wording when the answer contains no numbers.
7. `X-Admin-Key` comparison now uses constant-time HMAC; security headers were added; private-file 404 messages were unified; legacy upload filenames were constrained; and login rate limiting no longer throttles read-only `/auth/me` calls.

## 3. Observations Left Unfixed

- Errors after the first streamed byte are shown as text inside the stream; this is a documented tradeoff.
- Guest-history freshness timestamps are set at request time; risk is limited because page closure clears the guest record.
- A rare race can occur between upload/delete and a simultaneous search in the thread pool.
- `must_change_password` is displayed but not enforced; this depends on admissions-system integration.
- Cache-hit turns are stored without a vector and therefore may be excluded from later semantic-memory selection.

## 4. Render Launch Checklist

1. Set `ALLOW_PUBLIC_REGISTRATION=false` when connected to real admissions.
2. Set `LEGACY_UNCATALOGUED_FILES_PUBLIC=false`; all files have now been normalized.
3. Delete `ADMIN_BOOTSTRAP_PASSWORD` after first login and password change.
4. Keep `API_CORS_ORIGINS` empty while the interface is served by the same backend.
5. The local `.env` key is the 20B test key; the paid Render key must not be used for testing.
