"""The names the university's own records use for its faculties and programmes.

Three layers of query understanding used to match a name the way a string
matcher does — «كلية التجارة» simply did not equal «كلية الاقتصاد والعلوم
الإدارية», so a filter built from the user's words zeroed every piece of
evidence and the answer became «لا توجد معلومات» about a faculty the corpus
documents in full.  The same happened to «الملتيميديا» against «الوسائط
المتعددة».

Nothing in this module is a fact about the university.  The official names are
read from the loaded corpus, the historical names are read from the sentences
in which the corpus states them, and the only hand-written entries are surface
spellings — a loanword, a colloquial clipping — that no corpus sentence can
derive.  Every one of them resolves *to a canonical name that must already be
present in the loaded corpus*: an entry whose target is absent stays inert, so
vocabulary can never introduce a programme the university does not offer.

The recogniser also runs the other way.  ``longest_name_in`` scans a noisy span
for the longest real name inside it, which is how «قديش الساعه الملتيميديا»
becomes «الوسائط المتعددة» instead of a filter that matches nothing.  That is a
whitelist of names the corpus actually holds, not a blacklist of noise words —
the layer stops guessing at names and starts recognising them.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from app.text_norm import normalize_arabic

_FACULTY_PREFIX_RE = re.compile(r"^(?:كليه|كلية)\s+")
# Arabic punctuation lives in the same Unicode block as Arabic letters, so the
# separator class names the letters instead of guessing at the block: «؟» and
# «،» are boundaries, «ة» is not.
_PUNCTUATION_RE = re.compile(
    r"[^0-9A-Za-zء-ي٠-٩ٱ-ۓ]+"
)
# A clitic binds to the front of the first word of a name and nothing else:
# «بالتمريض» is «التمريض», «للملتيميديا» is «الملتيميديا».
_ARTICLE_CLITICS = ("وال", "فال", "بال", "كال", "لل")
_BARE_CLITICS = ("و", "ف", "ب", "ك", "ل")

# «كلية التجارة أصبح اسمها: الاقتصاد والعلوم الإدارية»
_BECAME_RE = re.compile(
    r"(?P<old>[^.،:؛\n]{3,60}?)\s*(?:اصبح|أصبح)\s+اسم(?:ها|ه)\s*:?\s*"
    r"(?P<new>[^.،:؛\n]{3,60})"
)
# «… والاقتصاد والعلوم الإدارية (الاسم الجديد لكلية التجارة)» — the new name is
# whatever the sentence was naming immediately before the parenthesis, so it is
# read backwards from the bracket rather than forwards from the start.
_NEW_NAME_OF_RE = re.compile(
    r"\(\s*الاسم\s+الجديد\s+ل\s*(?P<old>[^)]{3,60})\)"
)
_TAIL_DELIMITERS = re.compile(r"[،.:؛()\"']")


def _renamings(text: str) -> list[tuple[str, str]]:
    """(old name, new name) pairs the approved text states about itself."""
    pairs: list[tuple[str, str]] = []
    for match in _BECAME_RE.finditer(text):
        pairs.append((match.group("old").strip(), match.group("new").strip()))
    for match in _NEW_NAME_OF_RE.finditer(text):
        head = _TAIL_DELIMITERS.split(text[: match.start()])[-1].strip()
        words = head.split()
        if not words:
            continue
        new = " ".join(words[-5:]).lstrip("و ").strip()
        if new:
            pairs.append((match.group("old").strip(), new))
    return pairs


# Surface spellings no corpus sentence can derive from the official name: a
# transliterated loanword, a clipping people actually type.  The target must
# exist in the loaded corpus or the entry does nothing.
_SURFACE_SYNONYMS: dict[str, str] = {
    "الملتيميديا": "الوسائط المتعددة",
    "ملتيميديا": "الوسائط المتعددة",
    "المالتيميديا": "الوسائط المتعددة",
    "مالتيميديا": "الوسائط المتعددة",
    "multimedia": "الوسائط المتعددة",
    "الوسائط": "الوسائط المتعددة",
    "الميديا": "الوسائط المتعددة",
    "it": "تكنولوجيا المعلومات",
    "الايتي": "تكنولوجيا المعلومات",
    "تقنيه المعلومات": "تكنولوجيا المعلومات",
    "cs": "علم الحاسوب",
    "ai": "هندسة الذكاء الاصطناعي",
}


@dataclass(slots=True)
class NameVocabulary:
    """A resolver over one loaded corpus.  Empty means «behave as before»."""

    canonical_by_surface: dict[str, str] = field(default_factory=dict)
    canonical_by_kind_surface: dict[str, dict[str, str]] = field(
        default_factory=dict
    )
    kind_by_canonical: dict[str, str] = field(default_factory=dict)
    spellings_by_canonical: dict[str, list[str]] = field(default_factory=dict)
    spellings_by_kind_canonical: dict[str, dict[str, list[str]]] = field(
        default_factory=dict
    )
    parent_faculties_by_program: dict[str, list[str]] = field(
        default_factory=dict
    )
    programs_by_faculty_degree: dict[str, dict[str, list[str]]] = field(
        default_factory=dict
    )
    host_institution: str | None = None
    _by_length: list[tuple[int, str, str]] = field(default_factory=list)
    _max_tokens: int = 1

    def __bool__(self) -> bool:
        return bool(self.canonical_by_surface)

    def foreign_institutions_in(self, text: object) -> list[str]:
        """Universities the question names that are not the one we document.

        «جامعة الأزهر» is a question about somewhere else; «الجامعة الإسلامية»
        is a question about here.  Until the corpus has said its own name often
        enough to be sure of it, this returns nothing and every caller keeps
        its previous behaviour.
        """
        if not self.host_institution:
            return []
        named = _INSTITUTION_RE.findall(_key(text))
        return [name for name in named if name != self.host_institution]

    def names_host_institution(self, text: object) -> bool:
        """Whether a span names *this* university rather than another one.

        The positive counterpart of ``foreign_institutions_in``: that one
        reports the other institutions a sentence names, this one reports
        whether ours is among them.  A caller deciding whether a follow-up has
        come back to us needs both, and neither is a guess — the host name is
        read from how often the corpus names itself.
        """
        if not self.host_institution:
            return False
        return self.host_institution in _INSTITUTION_RE.findall(_key(text))

    def restate_institution(
        self, text: str, previous_texts: list[str]
    ) -> str:
        """Re-spell a named institution the way the turn that introduced it did.

        A correction narrows its subject; it rarely renames it.  When the user
        re-types the institution and drops an alef — «جامعة الزهر» for the
        «جامعة الأزهر» of the turn before — the two are one name, and reading
        them as two loses the subject outright.  The repair is confined to the
        name slot of the institution phrase and to a single alef, so a real
        correction (another name, another number) can never be undone by it,
        and it stands aside for any name the corpus itself holds.
        """
        if not text or not previous_texts:
            return text
        earlier: dict[str, str] = {}
        for previous in previous_texts:
            for match in _INSTITUTION_RE.finditer(str(previous)):
                earlier.setdefault(_key(match.group(1)), match.group(1))
        if not earlier:
            return text

        def _restate(match: re.Match) -> str:
            surface = match.group(1)
            key = _key(surface)
            if key in earlier or key == self.host_institution:
                return match.group(0)
            if self.canonical_by_surface.get(key):
                return match.group(0)
            for previous_key, previous_surface in earlier.items():
                if _one_alef_apart(key, previous_key):
                    return match.group(0).replace(surface, previous_surface)
            return match.group(0)

        return _INSTITUTION_RE.sub(_restate, text)

    def official_name(self, surface: object) -> str | None:
        """The name as the records spell it, for a surface form.

        Returns the records' own spelling rather than the normalized key, so a
        value taken from here can be compared against stored metadata and can
        be shown to the user without looking mangled.
        """
        canonical = self.resolve(surface)
        if not canonical:
            return None
        spellings = self.spellings_by_canonical.get(canonical) or []
        return spellings[0] if spellings else canonical

    def official_name_in(self, text: object) -> str | None:
        """As ``longest_name_in``, but spelled the way the records spell it."""
        canonical = self.longest_name_in(text)
        if not canonical:
            return None
        spellings = self.spellings_by_canonical.get(canonical) or []
        return spellings[0] if spellings else canonical

    def official_name_as(self, surface: object, kind: str) -> str | None:
        """The records' spelling for a surface within one entity kind."""
        canonical = self.resolve_as(surface, kind)
        if not canonical:
            return None
        spellings = (
            self.spellings_by_kind_canonical.get(str(kind), {}).get(canonical)
            or []
        )
        return spellings[0] if spellings else canonical

    def official_name_in_as(self, text: object, kind: str) -> str | None:
        """The longest typed name in a span, in its stored spelling.

        Faculty and programme rows may deliberately share a short surface.
        A typed caller must not inherit whichever spelling happened to be
        observed first for the other kind.
        """
        canonical = self.longest_name_in_as(text, kind)
        if not canonical:
            return None
        spellings = (
            self.spellings_by_kind_canonical.get(str(kind), {}).get(canonical)
            or []
        )
        return spellings[0] if spellings else canonical

    def spellings_of(self, canonical: object) -> list[str]:
        """Every spelling the records themselves use for one name.

        The corpus stores «الهندسة» on some records and «كلية الهندسة» on
        others, so a metadata filter written from one spelling silently drops
        the other half.  A filter built from this list matches both.
        """
        return list(self.spellings_by_canonical.get(_key(canonical), ()))

    def spellings_of_as(self, canonical: object, kind: str) -> list[str]:
        """Every records-backed spelling for one canonical name and kind."""
        resolved = self.resolve_as(canonical, kind) or _key(canonical)
        return list(
            self.spellings_by_kind_canonical.get(str(kind), {}).get(
                resolved, ()
            )
        )

    def parent_faculties_of(self, program: object) -> list[str]:
        """Corpus-backed parent faculties for one canonical programme.

        The relation is learned only from records that declare both
        ``scope.program`` and ``scope.faculty`` (or their data equivalents).
        Returning the records' display spelling lets evidence binding follow a
        real parent record without changing the Semantic programme entity into
        a faculty.
        """
        canonical = self.resolve_as(program, "program") or _key(program)
        parents = self.parent_faculties_by_program.get(canonical, ())
        result: list[str] = []
        for parent in parents:
            spellings = (
                self.spellings_by_kind_canonical
                .get("faculty", {})
                .get(parent, ())
            )
            result.append(spellings[0] if spellings else parent)
        return result

    def programs_of_faculty(
        self, faculty: object, degree: object = None
    ) -> list[str]:
        """Corpus-backed child programmes, optionally within one degree."""
        canonical = self.resolve_as(faculty, "faculty") or _key(faculty)
        if degree not in (None, ""):
            aliases = {
                "bachelor": {"bachelor", "بكالوريوس"},
                "masters": {"masters", "master", "ماجستير"},
                "phd": {"phd", "دكتوراه"},
                "diploma": {"diploma", "دبلوم"},
            }
            degree_key = _key(degree)
            wanted = aliases.get(degree_key, {degree_key})
            programs = list(dict.fromkeys(
                program
                for key, values in self.programs_by_faculty_degree.get(
                    canonical, {}
                ).items()
                if key in wanted
                for program in values
            ))
        else:
            programs = [
                program
                for program, parents in self.parent_faculties_by_program.items()
                if canonical in parents
            ]
        result: list[str] = []
        for program in programs:
            spellings = (
                self.spellings_by_kind_canonical
                .get("program", {})
                .get(program, ())
            )
            result.append(spellings[0] if spellings else program)
        return result

    def unique_program_in_scope(
        self, surface: object, *, faculty: object, degree: object,
    ) -> str | None:
        """Resolve a spelling variant inside one unambiguous degree scope.

        Semantic models sometimes omit Arabic definite articles (for example
        ``هندسة معمارية`` for ``الهندسة المعمارية (عام)``).  Treating that as
        a global alias is unsafe when bachelor and postgraduate programmes, or
        sibling variants, share the same lexical core.  The degree is required;
        a validated faculty narrows it further when present.  Exactly one
        corpus child must match after removing articles and a trailing category
        marker.
        """
        if not str(degree or "").strip():
            return None
        wanted = _articleless_program_key(surface)
        if not wanted:
            return None
        matches: list[str] = []
        faculties = (
            [faculty]
            if str(faculty or "").strip()
            else [
                spellings[0] if spellings else canonical
                for canonical, spellings in self.spellings_by_kind_canonical
                .get("faculty", {}).items()
            ]
        )
        for scoped_faculty in faculties:
            for program in self.programs_of_faculty(scoped_faculty, degree):
                if _articleless_program_key(program) != wanted:
                    continue
                canonical = self.resolve_as(program, "program") or _key(program)
                if canonical not in matches:
                    matches.append(canonical)
        if len(matches) != 1:
            return None
        spellings = (
            self.spellings_by_kind_canonical.get("program", {}).get(
                matches[0], ()
            )
        )
        return spellings[0] if spellings else matches[0]

    def unique_program_fragment_in_scope(
        self, surface: object, *, faculty: object = None, degree: object,
    ) -> str | None:
        """Resolve a shortened programme name only inside an academic scope.

        This is intentionally stricter than the ordinary name recogniser and
        exists for resource requests such as ``خطة الطب``.  A whole-token
        fragment must identify exactly one corpus programme.  The sole
        multi-match exception is a records-backed programme family with one
        explicit ``(عام)`` parent and slash-delimited child variants; in that
        case the parent is the unqualified programme.  Other variants remain
        ambiguous, so a language track can never lend its link to another.
        """
        if not str(degree or "").strip():
            return None
        wanted_tokens = _articleless_program_key(surface).split()
        if not wanted_tokens:
            return None

        candidates: list[tuple[str, str]] = []
        faculties = (
            [faculty]
            if str(faculty or "").strip()
            else [
                spellings[0] if spellings else canonical
                for canonical, spellings in self.spellings_by_kind_canonical
                .get("faculty", {}).items()
            ]
        )
        for scoped_faculty in faculties:
            for program in self.programs_of_faculty(scoped_faculty, degree):
                canonical = self.resolve_as(program, "program") or _key(program)
                if any(existing == canonical for existing, _ in candidates):
                    continue
                program_tokens = _articleless_program_key(program).split()
                width = len(wanted_tokens)
                if not any(
                    program_tokens[index:index + width] == wanted_tokens
                    for index in range(len(program_tokens) - width + 1)
                ):
                    continue
                spellings = (
                    self.spellings_by_kind_canonical.get("program", {}).get(
                        canonical, ()
                    )
                )
                candidates.append((
                    canonical, spellings[0] if spellings else program,
                ))

        if len(candidates) == 1:
            return candidates[0][1]
        # One word is too weak to choose a parent from a programme family.
        if len(wanted_tokens) < 2:
            return None
        general = [
            item for item in candidates
            if re.search(r"\(\s*عام\s*\)\s*$", item[1])
        ]
        if len(general) != 1:
            return None
        general_name = general[0][1]
        general_base = re.sub(
            r"\s*\(\s*عام\s*\)\s*$", "", general_name,
        ).strip()
        general_key = _articleless_program_key(general_base)
        if not general_key:
            return None
        children = [item for item in candidates if item != general[0]]
        if not children or not all(
            "/" in display
            and _articleless_program_key(display.split("/", 1)[0]) == general_key
            for _canonical, display in children
        ):
            return None
        return general_name

    def unique_program_approximate_in_scope(
        self, surface: object, *, faculty: object = None, degree: object,
        min_similarity: float = 0.82, min_margin: float = 0.06,
    ) -> str | None:
        """Resolve one conservative colloquial spelling inside a typed scope.

        Exact names and whole-token fragments must be attempted first.  This
        resource-only path requires two words, a shared programme word, one
        uniquely best corpus programme, and a clear score margin.  It accepts
        derivational wording such as ``هندسة الكهرباء`` for ``الهندسة
        الكهربائية`` without creating a global alias or mixing variants.
        """
        if not str(degree or "").strip():
            return None
        wanted = _articleless_program_key(surface)
        wanted_tokens = wanted.split()
        if len(wanted_tokens) < 2:
            return None

        candidates: list[tuple[float, str, str]] = []
        faculties = (
            [faculty]
            if str(faculty or "").strip()
            else [
                spellings[0] if spellings else canonical
                for canonical, spellings in self.spellings_by_kind_canonical
                .get("faculty", {}).items()
            ]
        )
        seen: set[str] = set()
        for scoped_faculty in faculties:
            for program in self.programs_of_faculty(scoped_faculty, degree):
                canonical = self.resolve_as(program, "program") or _key(program)
                if canonical in seen:
                    continue
                seen.add(canonical)
                candidate = _articleless_program_key(program)
                candidate_tokens = candidate.split()
                if not candidate_tokens:
                    continue
                if (
                    wanted_tokens[0] != candidate_tokens[0]
                    and not set(wanted_tokens).intersection(candidate_tokens)
                ):
                    continue
                score = SequenceMatcher(None, wanted, candidate).ratio()
                if score < min_similarity:
                    continue
                spellings = (
                    self.spellings_by_kind_canonical.get("program", {}).get(
                        canonical, ()
                    )
                )
                candidates.append((
                    score,
                    canonical,
                    spellings[0] if spellings else program,
                ))

        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return None
        if (
            len(candidates) > 1
            and candidates[0][0] - candidates[1][0] < min_margin
        ):
            return None
        return candidates[0][2]

    def resolve(self, surface: object) -> str | None:
        """The official name for a surface form, or None when unrecognised."""
        key = _key(surface)
        if not key:
            return None
        found = self.canonical_by_surface.get(key)
        if found:
            return found
        bare = _FACULTY_PREFIX_RE.sub("", key).strip()
        if bare and bare != key:
            return self.canonical_by_surface.get(bare)
        return self.canonical_by_surface.get(f"كليه {key}")

    def kind_of(self, canonical: object) -> str | None:
        """``faculty`` or ``program`` for a canonical name."""
        return self.kind_by_canonical.get(_key(canonical))

    def resolve_as(self, surface: object, kind: str) -> str | None:
        """Resolve a surface only within one academic entity kind.

        A spelling such as ``IT`` may name both a faculty and a programme in
        the corpus.  The untyped resolver keeps its compatibility behaviour,
        while callers with an explicit wording cue can avoid whichever kind
        happened to be declared first during ingestion.
        """
        mapping = self.canonical_by_kind_surface.get(str(kind), {})
        key = _key(surface)
        if not key or not mapping:
            return None
        found = mapping.get(key)
        if found:
            return found
        bare = _FACULTY_PREFIX_RE.sub("", key).strip()
        if bare and bare != key:
            return mapping.get(bare)
        return mapping.get(f"كليه {key}")

    def longest_name_in_as(self, text: object, kind: str) -> str | None:
        """Return the longest corpus name in ``text`` for one entity kind."""
        mapping = self.canonical_by_kind_surface.get(str(kind), {})
        tokens = _key(text).split()
        if not tokens or not mapping:
            return None
        best: str | None = None
        best_length = 0
        span = max(1, self._max_tokens)
        for start, head in enumerate(tokens):
            heads = _declitic_forms(head)
            stop = min(len(tokens), start + span)
            for end in range(stop, start, -1):
                tail = tokens[start + 1 : end]
                for candidate_head in heads:
                    phrase = " ".join([candidate_head, *tail])
                    canonical = mapping.get(phrase)
                    if canonical and len(phrase) > best_length:
                        best, best_length = canonical, len(phrase)
        return best

    def longest_name_in(self, text: object) -> str | None:
        """The longest official name contained in a span of user words.

        Matching is over whole words, so «الطب» never surfaces inside
        «المطبوعات».  Longest wins, so «هندسة النظم الذكية» is not shortened to
        «الهندسة».  Because this is a whitelist of names the corpus holds, a
        stripped clitic can only ever produce a name the university documents.
        """
        tokens = _key(text).split()
        if not tokens:
            return None
        best: str | None = None
        best_length = 0
        span = max(1, self._max_tokens)
        for start, head in enumerate(tokens):
            heads = _declitic_forms(head)
            stop = min(len(tokens), start + span)
            for end in range(stop, start, -1):
                tail = tokens[start + 1 : end]
                for candidate_head in heads:
                    phrase = " ".join([candidate_head, *tail])
                    canonical = self.canonical_by_surface.get(phrase)
                    if canonical and len(phrase) > best_length:
                        best, best_length = canonical, len(phrase)
        return best

    def names_in(self, text: object) -> list[str]:
        """Every official name in a span, longest-first and non-overlapping.

        ``longest_name_in`` answers «what is this about?» and returns one
        name, so a comparison sentence («الفرق بين هندسة الحاسوب وال it»)
        yields only the longer side and the second entity is never retrieved
        for. This returns both, in reading order, each canonical name once.
        """
        tokens = _key(text).split()
        if not tokens:
            return []
        span = max(1, self._max_tokens)
        matches: list[tuple[int, int, str]] = []
        for start, head in enumerate(tokens):
            heads = _declitic_forms(head)
            stop = min(len(tokens), start + span)
            for end in range(stop, start, -1):
                tail = tokens[start + 1 : end]
                for candidate_head in heads:
                    phrase = " ".join([candidate_head, *tail])
                    canonical = self.canonical_by_surface.get(phrase)
                    if canonical:
                        matches.append((start, end, canonical))
                        break
                else:
                    continue
                break
        # الأطول أولاً كي لا يبتلع اسمٌ قصير مدىً يخص اسماً أطول يحتويه.
        matches.sort(key=lambda item: (item[0] - item[1], item[0]))
        claimed: set[int] = set()
        found: list[tuple[int, str]] = []
        for start, end, canonical in matches:
            positions = set(range(start, end))
            if positions & claimed:
                continue
            claimed |= positions
            found.append((start, canonical))
        result: list[str] = []
        for _start, canonical in sorted(found):
            if canonical not in result:
                result.append(canonical)
        return result


def _key(value: object) -> str:
    """One spelling rule for both sides of every comparison.

    Punctuation becomes a boundary rather than part of a word, so «كلية
    الهندسة؟» and «الهندسة المعمارية / تصميم داخلي» compare the same way the
    records spell them.  The records' own spellings are kept verbatim in
    ``spellings_by_canonical`` for filters that must match stored values.
    """
    return _PUNCTUATION_RE.sub(" ", normalize_arabic(str(value or ""))).strip().casefold()


_INSTALLED = NameVocabulary()
_LOCK = threading.Lock()
_OBSERVED: dict[str, list] = {}


def installed() -> NameVocabulary:
    return _INSTALLED


def install(vocabulary: NameVocabulary) -> None:
    global _INSTALLED
    with _LOCK:
        _INSTALLED = vocabulary


def observe(collection_name: str, records: object) -> NameVocabulary:
    """Fold one published collection into the installed vocabulary.

    Collections are published one at a time, and a name may be declared in one
    and referred to in another, so the vocabulary is rebuilt from everything
    published so far rather than merged incrementally.  Re-publishing a
    collection replaces its own contribution instead of duplicating it.
    """
    usable = [item for item in (records or []) if isinstance(item, dict)]
    with _LOCK:
        if usable:
            _OBSERVED[collection_name] = usable
        else:
            _OBSERVED.pop(collection_name, None)
        merged = [item for group in _OBSERVED.values() for item in group]
    vocabulary = build(merged)
    install(vocabulary)
    return vocabulary


def forget(collection_name: str) -> None:
    """Drop a removed collection's names and rebuild without them."""
    with _LOCK:
        existed = _OBSERVED.pop(collection_name, None) is not None
        merged = [item for group in _OBSERVED.values() for item in group]
    if existed:
        install(build(merged))


# «جامعة الإسلامية» / «الجامعة الإسلامية» — the institution a sentence names.
# The definite article is required so «جامعة أخرى» and «جامعة في غزة» are not
# read as names.
_INSTITUTION_RE = re.compile(r"(?:ال)?جامع[هة]\s+(ال[ء-ي]{3,18})")
# The corpus is about one university and says so constantly.  Both numbers are
# deliberately conservative: below them the name stays unknown and every caller
# keeps its previous behaviour rather than acting on a guess.
_HOST_MIN_MENTIONS = 20
_HOST_MIN_DOMINANCE = 3.0


def _one_alef_apart(shorter: str, longer: str) -> bool:
    """Whether two normalized names differ by exactly one alef.

    The alef is the letter Arabic typing drops most and the one whose absence
    changes nothing a reader hears, so it is the only difference narrow enough
    to call two spellings one name without guessing.  Anything wider — another
    letter, another word, another digit — is a different name and stays one.
    """
    if len(shorter) > len(longer):
        shorter, longer = longer, shorter
    if len(longer) - len(shorter) != 1:
        return False
    return any(
        letter == "ا" and longer[:index] + longer[index + 1:] == shorter
        for index, letter in enumerate(longer)
    )


def _host_institution(prose: list[str]) -> str | None:
    """The university these records are about, read from how often it is named."""
    counts: dict[str, int] = {}
    for text in prose:
        for name in _INSTITUTION_RE.findall(_key(text)):
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return None
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    best, best_count = ranked[0]
    if best_count < _HOST_MIN_MENTIONS:
        return None
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if runner_up and best_count < runner_up * _HOST_MIN_DOMINANCE:
        return None
    return best


_MIN_SURFACE_LEN = 3
# Words that are a category, not a name.  A surface made only of these would
# match every record: «برنامج», «تخصص», «كلية».
_CATEGORY_ONLY = frozenset({
    "كليه", "كليات", "برنامج", "برامج", "تخصص", "تخصصات", "قسم", "اقسام",
    "مسار", "مسارات", "بكالوريوس", "ماجستير", "دكتوراه", "دبلوم", "عام",
})


def _usable(surface: str) -> bool:
    if len(surface) < _MIN_SURFACE_LEN and surface not in {"it", "cs", "ai", "طب"}:
        return False
    tokens = [t for t in _FACULTY_PREFIX_RE.sub("", surface).split() if t]
    return bool(tokens) and not all(token in _CATEGORY_ONLY for token in tokens)


def _without_trailing_category(name: str) -> str:
    tokens = name.split()
    while tokens and tokens[-1] in _CATEGORY_ONLY:
        tokens.pop()
    return " ".join(tokens)


def _articleless_program_key(value: object) -> str:
    """Narrow comparison key used only by ``unique_program_in_scope``."""
    tokens = _without_trailing_category(_key(value)).split()
    return " ".join(
        token[2:] if token.startswith("ال") and len(token) > 4 else token
        for token in tokens
    )


def _declitic_forms(token: str) -> tuple[str, ...]:
    """A word as typed, plus what it is once a bound prefix comes off."""
    forms = [token]
    for clitic in _ARTICLE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic) :]
            if len(rest) >= _MIN_SURFACE_LEN:
                forms.append(f"ال{rest}")
                forms.append(rest)
            return tuple(forms)
    for clitic in _BARE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic) :]
            if len(rest) >= _MIN_SURFACE_LEN:
                forms.append(rest)
            break
    if token.startswith("ال") and len(token) > 4:
        forms.append(token[2:])
    return tuple(forms)


# An Arabic marker keeps its identity through inflection but not into a new
# word: «الجامعات» is still «جامع», «الأندلس» is not «الآن».
_MARKER_TAILS = frozenset({
    "", "ه", "ي", "ا", "ات", "ان", "ين", "ون", "نا", "هم", "ها", "هن",
    "كم", "تي", "تك", "تنا", "ته", "يه", "ت", "تم", "وا", "يا", "هما",
})


def marker_hits(text: object, markers: object) -> list[str]:
    """Which of ``markers`` the text actually uses as words.

    A naked substring test made «الأندلس» contain «الآن» and «جامعة الأزهر»
    contain «جامع», so a history question and a question about a different
    university were both handled as live IUG business.  Here a marker has to
    start a word and may carry an inflectional tail, nothing more.  A
    multi-word marker is still compared as a phrase.
    """
    normalized = _key(text)
    tokens = normalized.split()
    if not tokens:
        return []
    forms: set[str] = set()
    for token in tokens:
        forms.update(_declitic_forms(token))
    hits: list[str] = []
    for marker in markers or ():
        key = _key(marker)
        if not key:
            continue
        if " " in key:
            if key in normalized:
                hits.append(marker)
            continue
        if any(
            form.startswith(key) and form[len(key):] in _MARKER_TAILS
            for form in forms
        ):
            hits.append(marker)
    return hits


def _walk(node: object):
    """Every string in an arbitrarily nested approved record."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk(value)


def build(
    records: object = None,
    *,
    texts: object = None,
) -> NameVocabulary:
    """Index one corpus: official names, recorded aliases, historical names.

    ``records`` are kb_v2 records (``scope.faculty`` / ``scope.program`` /
    ``retrieval.aliases``).  ``texts`` is any additional approved prose to mine
    for renaming sentences; when omitted the records' own strings are used.
    """
    canonical_by_surface: dict[str, str] = {}
    canonical_by_kind_surface: dict[str, dict[str, str]] = {
        "faculty": {},
        "program": {},
    }
    kind_by_canonical: dict[str, str] = {}
    spellings_by_canonical: dict[str, list[str]] = {}
    spellings_by_kind_canonical: dict[str, dict[str, list[str]]] = {
        "faculty": {},
        "program": {},
    }
    parent_faculties_by_program: dict[str, list[str]] = {}
    programs_by_faculty_degree: dict[str, dict[str, list[str]]] = {}
    official: set[str] = set()

    def declare(name: object, kind: str) -> str | None:
        key = _key(name)
        if not key or not _usable(key):
            return None
        # The records store both «الهندسة» and «كلية الهندسة» for one faculty.
        # The shorter form is the canonical one and the longer is a spelling of
        # it, so a filter never sees two names for the same place.
        bare = _FACULTY_PREFIX_RE.sub("", key).strip()
        canonical = bare if bare and bare != key and _usable(bare) else key
        official.add(canonical)
        kind_by_canonical.setdefault(canonical, kind)
        canonical_by_surface.setdefault(canonical, canonical)
        canonical_by_surface.setdefault(key, canonical)
        typed = canonical_by_kind_surface.setdefault(kind, {})
        typed.setdefault(canonical, canonical)
        typed.setdefault(key, canonical)
        # «هندسة النظم الذكية (عام)» is the general track of a family the user
        # names without the marker.  The bare family name resolves to it.
        trimmed = _without_trailing_category(canonical)
        if trimmed and trimmed != canonical and _usable(trimmed):
            canonical_by_surface.setdefault(trimmed, canonical)
            typed.setdefault(trimmed, canonical)
        seen = spellings_by_canonical.setdefault(canonical, [])
        raw = str(name or "").strip()
        if raw and raw not in seen:
            seen.append(raw)
        typed_seen = spellings_by_kind_canonical.setdefault(
            kind, {}
        ).setdefault(canonical, [])
        if raw and raw not in typed_seen:
            typed_seen.append(raw)
        return canonical

    def alias(surface: object, canonical: str, kind: str) -> None:
        key = _key(surface)
        if key and key != canonical and _usable(key) and key not in official:
            canonical_by_surface.setdefault(key, canonical)
            canonical_by_kind_surface.setdefault(kind, {}).setdefault(
                key, canonical
            )

    def relate(faculty: str, program: str, degree: object) -> None:
        parents = parent_faculties_by_program.setdefault(program, [])
        if faculty not in parents:
            parents.append(faculty)
        degree_key = _key(degree)
        if not degree_key:
            return
        faculty_programs = programs_by_faculty_degree.setdefault(
            faculty, {}
        ).setdefault(degree_key, [])
        if program not in faculty_programs:
            faculty_programs.append(program)

    for record in (records or []):
        if not isinstance(record, dict):
            continue
        scope = record.get("scope") if isinstance(record.get("scope"), dict) else {}
        data = record.get("data") if isinstance(record.get("data"), dict) else {}
        faculty = declare(
            scope.get("faculty") or data.get("faculty_name"), "faculty"
        )
        program = declare(
            scope.get("program") or data.get("program_name"), "program"
        )
        if faculty and program:
            relate(
                faculty,
                program,
                scope.get("degree_level")
                or data.get("degree_level")
                or data.get("degree")
                or data.get("academic_degree"),
            )
        # Canonical programme-catalog records enumerate the authoritative
        # child roster in ``data.programs``.  Use that relationship directly
        # instead of reconstructing the roster only from individual records;
        # otherwise one malformed/missing child metadata row silently changes
        # the faculty's program count.
        roster_degree = (
            data.get("degree_level")
            or scope.get("degree_level")
            or data.get("degree")
            or data.get("academic_degree")
        )
        roster = data.get("programs")
        if (
            faculty
            and roster_degree
            and record.get("record_type") == "program_catalog"
            and isinstance(roster, (list, tuple))
        ):
            for raw_program in roster:
                if not isinstance(raw_program, str):
                    continue
                roster_program = declare(raw_program, "program")
                if roster_program:
                    relate(faculty, roster_program, roster_degree)
        target = program or faculty
        target_kind = "program" if program else "faculty"
        if not target:
            continue
        retrieval = (
            record.get("retrieval")
            if isinstance(record.get("retrieval"), dict)
            else {}
        )
        for value in retrieval.get("aliases") or []:
            alias(value, target, target_kind)

    prose = list(texts) if texts is not None else [
        value for record in (records or []) for value in _walk(record)
    ]
    for text in prose:
        normalized = normalize_arabic(str(text or ""))
        if "اسم" not in normalized:
            continue
        for raw_old, raw_new in _renamings(normalized):
            old, new = _key(raw_old), _key(raw_new)
            if not old or not new or old == new:
                continue
            resolved = new if new in official else canonical_by_surface.get(new)
            if not resolved:
                resolved = canonical_by_surface.get(
                    _FACULTY_PREFIX_RE.sub("", new).strip()
                )
            # A renaming may only point at a name the corpus already
            # documents; otherwise it would invent a faculty.
            if not resolved or not _usable(old) or old in official:
                continue
            canonical_by_surface.setdefault(old, resolved)
            for typed in canonical_by_kind_surface.values():
                if resolved in typed:
                    typed.setdefault(old, resolved)
            bare_old = _FACULTY_PREFIX_RE.sub("", old).strip()
            if bare_old and bare_old != old and _usable(bare_old):
                canonical_by_surface.setdefault(bare_old, resolved)
                for typed in canonical_by_kind_surface.values():
                    if resolved in typed:
                        typed.setdefault(bare_old, resolved)


    for surface, target in _SURFACE_SYNONYMS.items():
        key, canonical = _key(surface), _key(target)
        resolved = canonical if canonical in official else canonical_by_surface.get(canonical)
        if resolved and key not in official:
            canonical_by_surface.setdefault(key, resolved)
            for typed in canonical_by_kind_surface.values():
                if resolved in typed:
                    typed.setdefault(key, resolved)

    by_length = sorted(
        (
            (len(surface), surface, canonical)
            for surface, canonical in canonical_by_surface.items()
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return NameVocabulary(
        canonical_by_surface=canonical_by_surface,
        canonical_by_kind_surface=canonical_by_kind_surface,
        kind_by_canonical=kind_by_canonical,
        spellings_by_canonical=spellings_by_canonical,
        spellings_by_kind_canonical=spellings_by_kind_canonical,
        parent_faculties_by_program=parent_faculties_by_program,
        programs_by_faculty_degree=programs_by_faculty_degree,
        host_institution=_host_institution(prose),
        _by_length=by_length,
        _max_tokens=max(
            (len(surface.split()) for surface in canonical_by_surface), default=1
        ),
    )


def build_from_repository() -> NameVocabulary:
    """Index the approved JSON in the working tree.

    Used by the offline probes and by the tests, so the vocabulary is checkable
    without a database.  The server installs the live corpus instead.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    records: list[dict] = []
    texts: list[str] = []
    for path in sorted((root / "exports").glob("*.json")) + sorted(
        (root / "data").glob("*.json")
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, list):
            records.extend(item for item in payload if isinstance(item, dict))
        elif isinstance(payload, dict):
            records.append(payload)
        texts.extend(_walk(payload))
    return build(records, texts=texts)


