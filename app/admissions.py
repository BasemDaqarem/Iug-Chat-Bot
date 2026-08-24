"""Structured admission facts extracted from uploaded JSON documents.

The general RAG index intentionally flattens documents for broad semantic
search. Admission percentages are different: a number is only meaningful
when it stays attached to its faculty, programme, degree and school branch.
This module keeps those fields atomic and answers matching questions without
combining unrelated chunks.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app import name_vocabulary
from app.embeddings import embed_query
from app.text_norm import normalize_arabic, tokenize


_DEGREE_BACHELOR = "بكالوريوس"
_GENERIC_ENTITY_TOKENS = {
    "كليه", "قسم", "برنامج", "تخصص", "مرحله", "درجه", "بكالوريوس", "عام",
}
_ADMISSION_INTENT_TOKENS = {
    "قبول", "تنسيق", "التحاق", "التحق", "ادخل", "دخول", "معدل", "نسبه", "ثانويه",
}
_NON_ADMISSION_TOPICS = {"سعر", "رسوم", "تكلفه", "ساعه"}


ELIGIBILITY_EVALUATOR_VERSION = "structured-admission-constraints-v2"


@dataclass(frozen=True)
class AdmissionFact:
    faculty: str
    program: str
    degree: str
    branches: Tuple[str, ...]
    min_percentage: Optional[float]
    source: str
    path: str
    effective_year: str = ""
    doc_index: int = -1

    def descriptor(self) -> str:
        branches = "، ".join(self.branches) if self.branches else "غير محدد"
        rate = (
            f"النسبة {self.min_percentage:g} بالمئة"
            if self.min_percentage is not None
            else "لا توجد نسبة دنيا رقمية في هذا السجل"
        )
        return (
            f"شروط القبول والحد الأدنى لمعدل الثانوية | كلية {self.faculty} | "
            f"برنامج {self.program} | درجة {self.degree} | الفروع {branches} | "
            f"{rate}"
        )

    def context_line(self) -> str:
        branches = "، ".join(self.branches) if self.branches else "غير محدد"
        rate = (
            f"{self.min_percentage:g}%"
            if self.min_percentage is not None
            else "غير مسجل"
        )
        return (
            f"المصدر: {self.source} | الكلية: {self.faculty} | البرنامج: {self.program} | "
            f"الدرجة: {self.degree} | الفروع: {branches} | "
            f"الحد الأدنى: {rate}"
        )


@dataclass(frozen=True)
class AdmissionResolution:
    answer: str
    facts: Tuple[AdmissionFact, ...]

    @property
    def top_chunks(self) -> List[str]:
        return [fact.context_line() for fact in self.facts]


@dataclass(frozen=True)
class ProgramEligibilityEvaluation:
    faculty: str
    program: str
    degree: str
    effective_year: str
    constraints: Dict[str, Dict[str, Any]]
    final_eligible: Optional[bool]
    evidence_state: str
    sources: Tuple[str, ...]
    evaluator_version: str = ELIGIBILITY_EVALUATOR_VERSION

    def as_metadata(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EligibilityEvaluation:
    target: str
    target_kind: str
    aggregate_status: str
    final_eligible: Optional[bool]
    evaluations: Tuple[ProgramEligibilityEvaluation, ...]
    facts: Tuple[AdmissionFact, ...]
    completeness_verified: bool
    missing_program_rule_count: int
    known_program_count: int = 0
    unevaluated_programs: Tuple[str, ...] = ()
    indeterminate_programs: Tuple[str, ...] = ()
    strategy: str = "structured_admission_constraint_evaluation"
    evaluator_version: str = ELIGIBILITY_EVALUATOR_VERSION
    student_constraints: Dict[str, Any] = field(default_factory=dict)

    def as_trace_metadata(self) -> Dict[str, Any]:
        program_evaluations = [
            {
                "subject": item.program,
                "evaluator_version": item.evaluator_version,
                "final_eligible": item.final_eligible,
                "evidence_state": item.evidence_state,
                "constraints": item.constraints,
            }
            for item in self.evaluations
        ]
        return {
            "evaluator_version": self.evaluator_version,
            "strategy": self.strategy,
            "target_kind": self.target_kind,
            "subject": self.target,
            "target": {
                "kind": self.target_kind,
                "subject": self.target,
            },
            "student_constraints": dict(self.student_constraints),
            "aggregate_status": self.aggregate_status,
            "final_eligible": self.final_eligible,
            "evaluation_count": len(self.evaluations),
            "known_program_count": self.known_program_count,
            "evaluated_program_count": len(self.evaluations),
            "completeness_verified": self.completeness_verified,
            "missing_program_rule_count": self.missing_program_rule_count,
            "not_evaluated_count": len(self.unevaluated_programs),
            "unevaluated_programs": list(self.unevaluated_programs),
            "indeterminate_count": len(self.indeterminate_programs),
            "indeterminate_programs": list(self.indeterminate_programs),
            "conclusive_program_count": sum(
                item.final_eligible is not None for item in self.evaluations
            ),
            "evaluations": program_evaluations,
            "program_evaluations": program_evaluations,
        }


    @property
    def top_chunks(self) -> List[str]:
        return list(dict.fromkeys(fact.context_line() for fact in self.facts))

    def prompt_block(self) -> str:
        aggregate_ar = {
            "eligible": "مؤهل وفق كل القيود المهيكلة المنطبقة",
            "ineligible": "غير مؤهل لأن قيداً مهيكلاً واحداً على الأقل فشل",
            "eligible_for_all": "مؤهل لكل البرامج ذات القواعد المكتملة",
            "eligible_for_some": "مؤهل لبعض البرامج فقط",
            "eligible_for_none": "غير مؤهل لأي برنامج ذي قاعدة مكتملة",
            "insufficient": "المعلومات المهيكلة غير كافية لحكم نهائي",
            "conflicting": "توجد قواعد مهيكلة متعارضة تمنع حكماً نهائياً",
        }
        lines = [
            "[تقييم أهلية مهيكل|admission_eligibility]",
            f"الهدف: {self.target_kind} | {self.target}",
            "تغطية التقييم: "
            f"{len(self.evaluations)} من "
            f"{self.known_program_count or len(self.evaluations)}",
            "النتيجة التجميعية: "
            + aggregate_ar.get(self.aggregate_status, self.aggregate_status),
            "اكتمال الحكم على جميع برامج الهدف: "
            + ("متحقق" if self.completeness_verified else "غير مكتمل"),
        ]
        if not self.completeness_verified:
            unresolved_count = (
                len(self.unevaluated_programs)
                + len(self.indeterminate_programs)
            )
            lines.append(
                "قاعدة الصياغة الإلزامية: لا تحكم على الكلية/الهدف كله "
                "بالقبول أو الرفض. اذكر نتيجة البرامج التي قُيّمت فقط، "
                f"وصرّح بأن {unresolved_count} برنامجاً "
                "مرتبطاً بالهدف لا تملك قيوده المهيكلة ما يكفي للحكم."
            )
            if self.unevaluated_programs:
                lines.append(
                    "البرامج غير المقيّمة: "
                    + "، ".join(self.unevaluated_programs)
                )
            if self.indeterminate_programs:
                lines.append(
                    "البرامج ذات التقييم غير المحسوم: "
                    + "، ".join(self.indeterminate_programs)
                )
        for item in self.evaluations:
            rate = item.constraints["rate"]
            branch = item.constraints["branch"]
            degree = item.constraints["degree_level"]
            final = (
                "نعم" if item.final_eligible is True
                else "لا" if item.final_eligible is False
                else "غير محسوم"
            )
            rate_ok = (
                "نعم" if rate["satisfied"] is True
                else "لا" if rate["satisfied"] is False
                else "غير محسوم"
            )
            branch_ok = (
                "نعم" if branch["satisfied"] is True
                else "لا" if branch["satisfied"] is False
                else "غير محسوم لأن السائل لم يذكر فرعه"
            )
            accepted = "، ".join(branch["accepted_values"]) or "غير محدد في السجل"
            student_rate = (
                f"{rate['student_value']}%"
                if rate["student_value"] is not None else "غير مقدم"
            )
            required_rate = (
                f"{rate['required_value']}%"
                if rate["required_value"] is not None else "غير مسجل"
            )
            lines.extend([
                f"- {item.faculty} | {item.program} | {item.degree}",
                "  قيد المعدل: "
                f"قيمة الطالب={student_rate}؛ "
                f"المطلوب={required_rate}؛ مستوفى={rate_ok}؛ "
                f"المصدر={rate['source']}",
                "  قيد الفرع: "
                f"فرع الطالب={branch['student_value'] or 'لم يذكره السائل (لا يُعد فشلاً)'}؛ "
                f"الفروع المقبولة={accepted}؛ مستوفى={branch_ok}؛ "
                f"المصدر={branch['source']}",
                "  قيد المرحلة: "
                f"المطلوب={degree['student_value']}؛ "
                f"المسجل={degree['required_value']}؛ "
                f"مستوفى={'نعم' if degree['satisfied'] else 'لا'}",
                f"  النتيجة النهائية للبرنامج: {final}",
            ])
            if item.effective_year:
                lines.append(f"  نسخة قاعدة القبول المختارة: {item.effective_year}")
        lines.append(
            "هذه النتيجة حُسبت من جميع القيود المهيكلة المنطبقة؛ "
            "اشرحها للمستخدم ولا تعِد حساب الأهلية من النصوص المجاورة."
        )
        return "\n".join(lines)

    def generation_instruction(self) -> str:
        """High-priority wording contract for the normal Answer LLM."""
        known = self.known_program_count or len(self.evaluations)
        coverage = f"{len(self.evaluations)} من {known}"
        wording_rules: list[str] = []
        unknown_branch = any(
            item.constraints["branch"].get("applicable")
            and item.constraints["branch"].get("student_value") in (None, "")
            for item in self.evaluations
        )
        if unknown_branch:
            wording_rules.append(
                "السائل لم يذكر فرعه في هذا الدور أو في حالة موثقة: لا تقل "
                "إنه من فرع غير مقبول ولا تعامل «غير مقدم» كفشل؛ اذكر الفرع "
                "المطلوب بصيغة شرطية فقط (مثلاً: إذا كنت من العلمي)."
            )
        failed_rates = [
            item.constraints["rate"].get("required_value")
            for item in self.evaluations
            if item.constraints["rate"].get("satisfied") is False
            and item.constraints["rate"].get("required_value") is not None
        ]
        if failed_rates:
            required = max(float(value) for value in failed_rates)
            wording_rules.append(
                "فشل المعدل وحده يكفي لرفض الأهلية بالشروط الحالية. إذا سأل "
                "عن طريقة ممكنة، فقل إنه لا يظهر مسار موثق يقبله بمعدله الحالي، "
                f"وأن بلوغ {required:g}% على الأقل شرط لازم للتقدم وفق القاعدة "
                "المختارة، لا أنه ضمان للقبول النهائي."
            )
        suffix = (" " + " ".join(wording_rules)) if wording_rules else ""
        if self.completeness_verified:
            return (
                "التقييم المهيكل للأهلية هو المرجع النهائي لهذا السؤال، "
                f"وقد غطى {coverage} برنامجاً. انقل نتيجته التجميعية كما هي "
                "ولا تعِد حساب الأهلية من المقاطع النصية المجاورة."
                + suffix
            )
        unresolved = len(self.unevaluated_programs) + len(
            self.indeterminate_programs
        )
        conclusive = max(0, known - unresolved)
        return (
            "تعليمات أهلية إلزامية: التقييم المهيكل أنشأ تغطية لـ"
            f"{coverage} برنامجاً، لكنه حسم {conclusive} من {known} فقط "
            f"وبقي {unresolved} غير محسوم. لا تبدأ الجواب بنعم أو لا، ولا تقل "
            "إن كل برامج الكلية تقبل أو ترفض السائل. ميّز صراحةً بين نتائج "
            "البرامج المقيّمة والبرامج التي لم تكتمل لها قاعدة تسمح بالحكم."
            + suffix
        )


@dataclass(frozen=True)
class EligibilityResultSet:
    """A structured discovery result produced by the shared evaluator.

    This object is the internal contract for state, diagnostics and evidence
    rendering. Arabic text is a view of this state, never an input used to
    reconstruct it.
    """

    filters: Dict[str, Any]
    evaluations: Tuple[ProgramEligibilityEvaluation, ...]
    members: Tuple[ProgramEligibilityEvaluation, ...]
    facts: Tuple[AdmissionFact, ...]
    completeness_verified: bool
    authorized_program_count: int
    unevaluated_programs: Tuple[str, ...] = ()
    indeterminate_programs: Tuple[str, ...] = ()
    strategy: str = "shared_admission_constraint_evaluator"
    evaluator_version: str = ELIGIBILITY_EVALUATOR_VERSION
    provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def unique_count(self) -> int:
        return len(self.members)

    def as_state(self) -> Dict[str, Any]:
        def member(item: ProgramEligibilityEvaluation) -> Dict[str, Any]:
            rate = item.constraints.get("rate", {})
            branch = item.constraints.get("branch", {})
            return {
                "faculty": item.faculty,
                "program": item.program,
                "degree": item.degree,
                "min_percentage": rate.get("required_value"),
                "branches": list(branch.get("accepted_values") or []),
                "effective_year": item.effective_year,
                "sources": list(item.sources),
            }

        return {
            "field": "programs",
            "kind": "eligible_programs",
            "state_authority": "canonical_structured_evaluator",
            "filters": dict(self.filters),
            "members": [member(item) for item in self.members],
            "unique_count": self.unique_count,
            "count": self.unique_count,
            "completeness_verified": self.completeness_verified,
            "strategy": self.strategy,
            "source": "shared_eligibility_evaluator",
            "evaluator_version": self.evaluator_version,
            "authorized_program_count": self.authorized_program_count,
            "evaluated_program_count": len(self.evaluations),
            "conclusive_program_count": sum(
                item.final_eligible is not None for item in self.evaluations
            ),
            "unevaluated_program_count": len(self.unevaluated_programs),
            "unevaluated_programs": list(self.unevaluated_programs),
            "indeterminate_program_count": len(self.indeterminate_programs),
            "indeterminate_programs": list(self.indeterminate_programs),
            "provenance": dict(self.provenance),
        }

    def as_trace_metadata(self) -> Dict[str, Any]:
        return {
            "source": "shared_eligibility_evaluator",
            "evaluator_version": self.evaluator_version,
            "strategy": self.strategy,
            "student_constraints": dict(self.filters),
            "member_count": self.unique_count,
            "authorized_program_count": self.authorized_program_count,
            "evaluated_program_count": len(self.evaluations),
            "conclusive_program_count": sum(
                item.final_eligible is not None for item in self.evaluations
            ),
            "completeness_verified": self.completeness_verified,
            "unevaluated_program_count": len(self.unevaluated_programs),
            "indeterminate_program_count": len(self.indeterminate_programs),
            "program_evaluations": [
                item.as_metadata() for item in self.evaluations
            ],
        }


def _scalar(value) -> Optional[str]:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None


def _strings(value) -> List[str]:
    if isinstance(value, list):
        return [text for item in value if (text := _scalar(item))]
    text = _scalar(value)
    return [text] if text else []


def _number(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 <= number <= 100 else None


def _branch_name(value: str) -> str:
    normalized = normalize_arabic(str(value)).strip().lower()
    normalized = normalized.replace(" فقط", "").strip()
    aliases = {
        "scientific": "علمي",
        "industrial": "صناعي",
        "literary": "أدبي",
        "sharia": "شرعي",
        "علمي": "علمي",
        "صناعي": "صناعي",
        "ادبي": "أدبي",
        "شرعي": "شرعي",
    }
    return aliases.get(normalized, str(value).replace("فقط", "").strip())


def _branches(value) -> Tuple[str, ...]:
    result = []
    for item in _strings(value):
        branch = _branch_name(item)
        if branch and branch not in result:
            result.append(branch)
    return tuple(result)


def _faculty_from_text(text: str) -> str:
    match = re.search(r"كلية\s+(.+?)(?:\s*[-–—]\s*|$)", str(text))
    return match.group(1).strip() if match else ""


def _default_faculty(collection: str, docs: Sequence[dict]) -> str:
    explicit = {
        str(doc.get("faculty_name")).strip()
        for doc in docs
        if isinstance(doc, dict) and _scalar(doc.get("faculty_name"))
    }
    if len(explicit) == 1:
        return next(iter(explicit))
    return _faculty_from_text(collection)


def _degree_from(node: dict, inherited: str) -> str:
    explicit = (
        _scalar(node.get("degree"))
        or _scalar(node.get("academic_degree"))
        or _scalar(node.get("degree_level"))
    )
    if explicit:
        return explicit
    category = str(node.get("category", ""))
    if "بكالوريوس" in category:
        return _DEGREE_BACHELOR
    return inherited


def _year_from(node: dict, inherited: str) -> str:
    for key in ("effective_year", "academic_year", "year"):
        if value := _scalar(node.get(key)):
            return value
    # Some canonical programme records keep the effective academic year in
    # their authoritative answer text instead of a dedicated year field.  A
    # year-qualified query used to filter those facts out even though the
    # exact year was present in the record.  Infer only when the record has a
    # single unambiguous academic year; explicit fields above always win and
    # records that mention multiple years remain intentionally unqualified.
    answer_text = _scalar(node.get("answer_text"))
    if answer_text:
        academic_years = list(dict.fromkeys(
            f"{start}/{end}"
            for start, end in re.findall(
                r"(20\d{2})\s*[/\-]\s*(20\d{2})",
                answer_text,
            )
        ))
        if len(academic_years) == 1:
            return academic_years[0]
    return inherited


_LABELLED_PERCENT_RE = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*%\s*لل(\w{3,12})"
)


def _labelled_percentages(value) -> List[Tuple[float, str]]:
    """نسب موسومة داخل قيمة نصية: «92% للطلاب و93% للطالبات».

    بعض المفاتيح الحقيقية غير قابلة للاختزال في رقم واحد (مفتاح الطب مقسوم
    بين الطلاب والطالبات) فيُخزَّن الحقل نصاً، وكانت ``_number`` تُرجع None
    فيسقط البرنامج من الكتالوج كلياً — فتغيب كلية الطب من القوائم التجميعية
    ومن أسئلة «معدلي X بقبلني؟». الوسم «لل<فئة>» شرط إلزامي، لذا القيم
    التحذيرية مثل «91% تخص العام السابق» لا تُلتقط.
    """
    if not isinstance(value, str) or "%" not in value:
        return []
    results: List[Tuple[float, str]] = []
    for match in _LABELLED_PERCENT_RE.finditer(value):
        number = float(match.group(1))
        label = match.group(2)
        if 40 <= number <= 100 and (number, label) not in results:
            results.append((number, label))
    return results


def _percentage_fields(
    node: dict,
) -> List[Tuple[float, Tuple[str, ...], str, str]]:
    results: List[Tuple[float, Tuple[str, ...], str, str]] = []
    allowed = _branches(node.get("allowed_high_school_branches"))

    generic = _number(node.get("min_high_school_percentage"))
    if generic is not None:
        results.append((generic, allowed, "min_high_school_percentage", ""))
    else:
        for number, label in _labelled_percentages(
            node.get("min_high_school_percentage")
        ):
            results.append((
                number,
                allowed,
                f"min_high_school_percentage[{label}]",
                f"لل{label}",
            ))

    direct = _number(node.get("min_percentage"))
    branch = _scalar(node.get("branch"))
    if direct is not None and branch:
        results.append((direct, (_branch_name(branch),), "min_percentage", ""))

    suffixes = {
        "min_high_school_percentage_scientific": ("علمي",),
        "min_high_school_percentage_industrial": ("صناعي",),
        "min_high_school_percentage_literary": ("أدبي",),
        "min_high_school_percentage_sharia": ("شرعي",),
        "min_high_school_percentage_literary_sharia": ("أدبي", "شرعي"),
    }
    for key, field_branches in suffixes.items():
        value = _number(node.get(key))
        if value is not None:
            results.append((value, field_branches, key, ""))
    return results


def extract_admission_facts(
    collection: str,
    docs: Sequence[dict],
) -> List[AdmissionFact]:
    """Extract atomic admission facts from the supported generic JSON shapes."""
    default_faculty = _default_faculty(collection, docs)
    facts: List[AdmissionFact] = []

    def walk(node, context: dict, path: str) -> None:
        if isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, dict(context), f"{path}[{index}]")
            return
        if not isinstance(node, dict):
            return

        local = dict(context)
        local["faculty"] = (
            _scalar(node.get("faculty_name"))
            or _scalar(node.get("faculty"))
            or _faculty_from_text(str(node.get("category", "")))
            or local.get("faculty", "")
        )
        local["degree"] = _degree_from(node, local.get("degree", ""))
        local["year"] = _year_from(node, local.get("year", ""))

        programs = []
        for key in ("program_name", "program", "department_name"):
            programs.extend(_strings(node.get(key)))
        programs.extend(_strings(node.get("departments")))
        if programs:
            local["programs"] = tuple(dict.fromkeys(programs))

        percentages = _percentage_fields(node)
        if percentages and local.get("faculty"):
            target_programs = local.get("programs") or ("عام",)
            degree = local.get("degree") or _DEGREE_BACHELOR
            for percentage, branches, field_name, audience in percentages:
                for program in target_programs:
                    # الوسم الجندري جزء من هوية المفتاح لا ملاحظة هامشية:
                    # «الطب البشري (للطلاب) 92» و«الطب البشري (للطالبات) 93»
                    # حقيقتان منفصلتان تدخلان الترتيب والمطابقة معاً.
                    labelled_program = (
                        f"{program} ({audience})" if audience else str(program)
                    )
                    facts.append(AdmissionFact(
                        faculty=str(local["faculty"]),
                        program=labelled_program,
                        degree=str(degree),
                        branches=tuple(branches),
                        min_percentage=percentage,
                        source=collection,
                        path=f"{path}.{field_name}" if path else field_name,
                        effective_year=str(local.get("year", "")),
                        doc_index=int(local.get("doc_index", -1)),
                    ))

        # A branch restriction is an independent admission constraint.  Some
        # canonical programme records carry the allowed branches even when a
        # programme-specific numeric cutoff is absent (for example a track
        # whose cutoff is not separately published).  The old extractor only
        # emitted facts inside the percentage block above, so those programmes
        # disappeared from branch eligibility evaluation entirely.
        #
        # When a nested admission_criteria object has a numeric or branch rule,
        # it is the more specific source and will be visited recursively.  Do
        # not also emit the broader top-level programme availability list,
        # which could otherwise weaken a precise "scientific only" rule.
        nested_criteria = node.get("admission_criteria")
        nested_has_specific_constraint = bool(
            (
                _percentage_fields(nested_criteria)
                or _branches(
                    nested_criteria.get("allowed_high_school_branches")
                )
            )
            if isinstance(nested_criteria, dict) else ()
        )
        branch_only = (
            _branches(node.get("allowed_high_school_branches"))
            if not percentages and not nested_has_specific_constraint else ()
        )
        if branch_only and local.get("faculty"):
            target_programs = local.get("programs") or ("عام",)
            degree = local.get("degree") or _DEGREE_BACHELOR
            for program in target_programs:
                facts.append(AdmissionFact(
                    faculty=str(local["faculty"]),
                    program=str(program),
                    degree=str(degree),
                    branches=tuple(branch_only),
                    min_percentage=None,
                    source=collection,
                    path=(
                        f"{path}.allowed_high_school_branches"
                        if path else "allowed_high_school_branches"
                    ),
                    effective_year=str(local.get("year", "")),
                    doc_index=int(local.get("doc_index", -1)),
                ))

        for key, value in node.items():
            if isinstance(value, (dict, list)):
                child_path = f"{path}.{key}" if path else key
                walk(value, dict(local), child_path)

    for index, doc in enumerate(docs):
        if isinstance(doc, dict):
            clean = {key: value for key, value in doc.items() if key not in ("_id", "__file_meta__")}
            walk(
                clean,
                {
                    "faculty": default_faculty,
                    "degree": "",
                    "year": "",
                    "doc_index": index,
                },
                f"doc[{index}]",
            )

    return list(dict.fromkeys(facts))


def _entity_tokens(value: str) -> set:
    return {token for token in tokenize(value) if token not in _GENERIC_ENTITY_TOKENS}


_DEGREE_ALIASES = {
    "bachelor": ("bachelor", "بكالوريوس"),
    "masters": ("masters", "master", "ماجستير"),
    "phd": ("phd", "دكتوراه"),
    "diploma": ("diploma", "دبلوم"),
}


def _same_entity(requested: str, actual: str, kind: str) -> bool:
    if normalize_arabic(requested) == normalize_arabic(actual):
        return True
    if kind == "program":
        audience_suffix = re.compile(r"\s*\(لل[^)]+\)\s*$")
        if normalize_arabic(requested) == normalize_arabic(
            audience_suffix.sub("", actual)
        ):
            return True
    vocabulary = name_vocabulary.installed()
    left = vocabulary.resolve_as(requested, kind)
    right = vocabulary.resolve_as(actual, kind)
    if left and right:
        return left == right
    if kind == "faculty":
        prefix = re.compile(r"^(?:كليه|كلية)\s+")
        return prefix.sub("", normalize_arabic(requested)).strip() == prefix.sub(
            "", normalize_arabic(actual)
        ).strip()
    return False


def _degree_matches(requested: str, actual: str) -> bool:
    requested_norm = normalize_arabic(str(requested)).lower()
    actual_norm = normalize_arabic(str(actual)).lower()
    aliases = _DEGREE_ALIASES.get(requested_norm, (requested_norm,))
    return any(normalize_arabic(alias).lower() in actual_norm for alias in aliases)


def _year_key(value: str) -> Tuple[int, int]:
    years = re.findall(r"20\d{2}", str(value or ""))
    if not years:
        return (0, 0)
    parsed = [int(year) for year in years[:2]]
    return (parsed[0], parsed[-1])


def _latest_rule_facts(
    facts: Sequence[AdmissionFact], requested_years: Sequence[str]
) -> List[AdmissionFact]:
    values = list(facts)
    if requested_years:
        matched = [
            fact for fact in values
            if all(year in fact.effective_year for year in requested_years)
        ]
        return matched
    explicit = [fact for fact in values if _year_key(fact.effective_year) != (0, 0)]
    if not explicit:
        return values
    latest = max(_year_key(fact.effective_year) for fact in explicit)
    return [fact for fact in explicit if _year_key(fact.effective_year) == latest]


def _constraint_source(
    provenance: Dict[str, Any] | None, key: str, fallback: str
) -> str:
    value = (provenance or {}).get(key)
    if (
        isinstance(value, dict)
        and value.get("source")
        and str(value["source"]) != "none"
    ):
        return str(value["source"])
    if isinstance(value, str) and value:
        return value
    return fallback


def evaluate_program_constraints(
    facts: Sequence[AdmissionFact], *, rate: Optional[float], branch: Optional[str],
    degree: str, provenance: Dict[str, Any] | None,
    requested_years: Sequence[str],
) -> Optional[ProgramEligibilityEvaluation]:
    """Evaluate one canonical program with the shared constraint kernel."""
    selected = _latest_rule_facts(facts, requested_years)
    if not selected:
        return None
    representative = sorted(
        selected,
        key=lambda fact: (
            fact.min_percentage is None,
            -float(fact.min_percentage) if fact.min_percentage is not None else 0,
            str(fact.source),
            str(fact.path),
        ),
    )[0]
    accepted = sorted({
        _branch_name(value)
        for fact in selected
        for value in (fact.branches or ())
        if _branch_name(value)
    })
    wanted_branch = _branch_name(branch) if branch else None
    branch_applicable = bool(accepted)
    branch_satisfied: Optional[bool]
    if not branch_applicable:
        branch_satisfied = None
    elif not wanted_branch:
        branch_satisfied = None
    else:
        branch_satisfied = wanted_branch in accepted

    matching_branch_facts = [
        fact for fact in selected
        if not fact.branches
        or (
            wanted_branch is not None
            and wanted_branch in {_branch_name(value) for value in fact.branches}
        )
    ]
    rate_facts = [
        fact for fact in (matching_branch_facts or list(selected))
        if fact.min_percentage is not None
    ]
    rate_values = sorted({float(fact.min_percentage) for fact in rate_facts})
    threshold = max(rate_values) if rate_values else None
    # Multiple values for the same requested branch in the same effective
    # version are conflicting rules.  Values for different branches are not.
    rate_conflict = bool(matching_branch_facts and len(rate_values) > 1)
    if rate is None or rate_conflict or threshold is None:
        rate_satisfied: Optional[bool] = None
    else:
        rate_satisfied = float(rate) >= threshold

    degree_satisfied = _degree_matches(degree, representative.degree)
    required_outcomes: List[Optional[bool]] = [
        rate_satisfied,
        degree_satisfied,
    ]
    if branch_applicable:
        required_outcomes.append(branch_satisfied)
    if any(value is False for value in required_outcomes):
        final_eligible: Optional[bool] = False
    elif all(value is True for value in required_outcomes):
        final_eligible = True
    else:
        final_eligible = None
    evidence_state = (
        "CONFLICTING_EVIDENCE"
        if rate_conflict
        else "SUPPORTED" if final_eligible is not None else "INCOMPLETE_EVIDENCE"
    )
    return ProgramEligibilityEvaluation(
        faculty=representative.faculty,
        program=representative.program,
        degree=representative.degree,
        effective_year=representative.effective_year,
        constraints={
            "rate": {
                "student_value": rate,
                "required_value": threshold,
                "applicable": threshold is not None,
                "satisfied": rate_satisfied,
                "conflict": rate_conflict,
                "source": _constraint_source(
                    provenance, "rate", "current_or_validated_state"
                ),
            },
            "branch": {
                "student_value": wanted_branch,
                "accepted_values": accepted,
                "applicable": branch_applicable,
                "satisfied": branch_satisfied,
                "source": _constraint_source(
                    provenance, "branch", "current_or_validated_state"
                ),
            },
            "degree_level": {
                "student_value": degree,
                "required_value": representative.degree,
                "applicable": True,
                "satisfied": degree_satisfied,
                "source": _constraint_source(
                    provenance, "degree_level", "admission_default_bachelor"
                ),
            },
        },
        final_eligible=final_eligible,
        evidence_state=evidence_state,
        sources=tuple(sorted({fact.source for fact in selected})),
    )


def evaluate_eligibility(
    facts: Sequence[AdmissionFact], *, target: str, target_kind: str,
    rate: Optional[float], branch: Optional[str], degree: Optional[str],
    question: str = "", allowed_collections: Optional[set[str]] = None,
    provenance: Dict[str, Any] | None = None,
) -> Optional[EligibilityEvaluation]:
    """Evaluate every corpus-backed admission constraint for one target.

    This is deliberately exhaustive over the authorized structured catalog.
    It never infers a restriction absent from ``AdmissionFact`` and never
    turns an unavailable catalog or unresolved target into a verified empty
    result.
    """
    if target_kind not in {"program", "faculty"} or not str(target).strip():
        return None
    authorized = [
        fact for fact in facts
        if allowed_collections is None or fact.source in allowed_collections
    ]
    if not authorized:
        return None
    requested_degree = degree or "bachelor"
    scoped = [
        fact for fact in authorized
        if _same_entity(
            target,
            fact.program if target_kind == "program" else fact.faculty,
            target_kind,
        )
        and _degree_matches(requested_degree, fact.degree)
    ]
    if not scoped:
        return None
    requested_years = list(dict.fromkeys(re.findall(r"20\d{2}", question)))
    generic_programs = {normalize_arabic("عام"), "general"}
    if target_kind == "faculty":
        explicit = [
            fact for fact in scoped
            if normalize_arabic(fact.program).lower() not in generic_programs
        ]
        rule_facts = explicit or scoped
    else:
        rule_facts = scoped

    grouped: Dict[Tuple[str, str, str], List[AdmissionFact]] = {}
    for fact in rule_facts:
        key = (
            normalize_arabic(fact.faculty),
            normalize_arabic(fact.program),
            normalize_arabic(fact.degree),
        )
        grouped.setdefault(key, []).append(fact)
    evaluations = tuple(
        item
        for group in grouped.values()
        if (item := evaluate_program_constraints(
            group,
            rate=rate,
            branch=branch,
            degree=requested_degree,
            provenance=provenance,
            requested_years=requested_years,
        )) is not None
    )
    if not evaluations:
        return None

    missing_program_rule_count = 0
    known_program_count = len(evaluations)
    unevaluated_programs: Tuple[str, ...] = ()
    indeterminate_programs: Tuple[str, ...] = tuple(
        item.program for item in evaluations
        if item.final_eligible is None
    )
    completeness_verified = not indeterminate_programs
    if target_kind == "faculty":
        known = name_vocabulary.installed().programs_of_faculty(
            target, requested_degree
        )
        known_program_count = len(known)
        evaluated_names = [item.program for item in evaluations]
        unevaluated_programs = tuple(
            program for program in known
            if not any(
                _same_entity(program, value, "program")
                for value in evaluated_names
            )
        )
        missing_program_rule_count = len(unevaluated_programs)
        # Faculty-wide completeness is query-specific.  A branch mismatch can
        # conclusively reject a programme even when its numeric threshold is
        # not separately published; an unresolved programme cannot be used to
        # make a faculty-wide claim.  The canonical roster is what proves that
        # every child programme was considered.
        completeness_verified = bool(known) and not unevaluated_programs and all(
            item.final_eligible is not None for item in evaluations
        )

    outcomes = [item.final_eligible for item in evaluations]
    conflicting = any(item.evidence_state == "CONFLICTING_EVIDENCE" for item in evaluations)
    if conflicting:
        aggregate_status = "conflicting"
        final_eligible = None
    elif target_kind == "program":
        final_eligible = (
            outcomes[0] if all(value == outcomes[0] for value in outcomes)
            else None
        )
        aggregate_status = (
            "eligible" if final_eligible is True
            else "ineligible" if final_eligible is False
            else "insufficient"
        )
    elif any(value is True for value in outcomes):
        if all(value is True for value in outcomes) and completeness_verified:
            aggregate_status = "eligible_for_all"
            final_eligible = True
        else:
            aggregate_status = "eligible_for_some"
            final_eligible = None
    elif all(value is False for value in outcomes) and completeness_verified:
        aggregate_status = "eligible_for_none"
        final_eligible = False
    else:
        aggregate_status = "insufficient"
        final_eligible = None

    selected_facts = tuple(dict.fromkeys(
        fact for group in grouped.values()
        for fact in _latest_rule_facts(group, requested_years)
    ))
    return EligibilityEvaluation(
        target=target,
        target_kind=target_kind,
        aggregate_status=aggregate_status,
        final_eligible=final_eligible,
        evaluations=evaluations,
        facts=selected_facts,
        completeness_verified=completeness_verified,
        missing_program_rule_count=missing_program_rule_count,
        known_program_count=known_program_count,
        unevaluated_programs=unevaluated_programs,
        indeterminate_programs=indeterminate_programs,
        student_constraints={
            "rate": rate,
            "branch": _branch_name(branch) if branch else None,
            "degree_level": requested_degree,
            "effective_years": requested_years,
        },
    )


def _dedupe_eligibility_members(
    evaluations: Sequence[ProgramEligibilityEvaluation],
) -> tuple[Tuple[ProgramEligibilityEvaluation, ...], int]:
    """عضوية (الكلية، البرنامج) المتطابقة تُسقط مرةً عن أحدث سنة مفعول.

    حدودُ المخرجات لا تتغير حقائقها: التكرار المطابق حرفياً بعد التطبيع
    وحده يُكوى، ولا يُدمج اسمان متشابهان ولا متغيران مختلفان فعلاً،
    والترتيب الأصلي للإدراج يبقى مرجع التعادل.
    """
    deduped: Dict[Tuple[str, str], ProgramEligibilityEvaluation] = {}
    dropped = 0
    for item in evaluations:
        key = (normalize_arabic(item.faculty), normalize_arabic(item.program))
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = item
            continue
        dropped += 1
        if _year_key(item.effective_year) > _year_key(existing.effective_year):
            deduped[key] = item
    return tuple(deduped.values()), dropped


def evaluate_eligible_programs(
    facts: Sequence[AdmissionFact], *, rate: Optional[float],
    branch: Optional[str], degree: Optional[str], question: str = "",
    allowed_collections: Optional[set[str]] = None,
    provenance: Dict[str, Any] | None = None,
    program_roster: Sequence[Dict[str, Any]] | None = None,
) -> Optional[EligibilityResultSet]:
    """Enumerate eligible programs through the same kernel as target checks.

    Every authorized program/rule group is evaluated, including branch-only
    facts.  A positive member requires ``final_eligible is True``.  Any
    indeterminate or conflicting program keeps the result useful but prevents
    it from being advertised as an exhaustive verified set.
    """
    authorized = [
        fact for fact in facts
        if allowed_collections is None or fact.source in allowed_collections
    ]
    if not authorized:
        return None
    requested_degree = degree or "bachelor"
    requested_years = list(dict.fromkeys(re.findall(r"20\d{2}", question)))
    generic_programs = {normalize_arabic("عام"), "general"}
    grouped: Dict[Tuple[str, str, str], List[AdmissionFact]] = {}
    for fact in authorized:
        if not _degree_matches(requested_degree, fact.degree):
            continue
        if normalize_arabic(fact.program).lower() in generic_programs:
            continue
        key = (
            normalize_arabic(fact.faculty),
            normalize_arabic(fact.program),
            normalize_arabic(fact.degree),
        )
        grouped.setdefault(key, []).append(fact)
    if not grouped:
        return None

    evaluations = tuple(
        item
        for group in grouped.values()
        if (item := evaluate_program_constraints(
            group,
            rate=rate,
            branch=branch,
            degree=requested_degree,
            provenance=provenance,
            requested_years=requested_years,
        )) is not None
    )
    if not evaluations:
        return None
    # حدود المخرجات: تكرار (الكلية، البرنامج) المطابق يُسقط هنا ولا يصل
    # إلى الحالة المهيكلة أو الجواب؛ التفاصيل في `_dedupe_eligibility_members`.
    members, duplicate_member_count = _dedupe_eligibility_members([
        item for item in evaluations if item.final_eligible is True
    ])
    known_programs: List[str] = []

    def remember_known(program: Any) -> None:
        value = str(program or "").strip()
        if value and not any(
            _same_entity(value, existing, "program")
            for existing in known_programs
        ):
            known_programs.append(value)

    for entry in program_roster or ():
        if not isinstance(entry, dict):
            continue
        roster_degree = str(entry.get("degree_level") or "").strip()
        if roster_degree and not _degree_matches(
            requested_degree, roster_degree
        ):
            continue
        remember_known(entry.get("program"))
    for group in grouped.values():
        if group:
            remember_known(group[0].program)

    unevaluated = tuple(
        program for program in known_programs
        if not any(
            _same_entity(program, item.program, "program")
            for item in evaluations
        )
    )
    indeterminate = tuple(
        item.program for item in evaluations if item.final_eligible is None
    )
    completeness_verified = bool(
        len(evaluations) == len(grouped)
        and not unevaluated
        and not indeterminate
        and all(
            item.evidence_state != "CONFLICTING_EVIDENCE"
            for item in evaluations
        )
    )
    selected_facts = tuple(dict.fromkeys(
        fact for group in grouped.values()
        for fact in _latest_rule_facts(group, requested_years)
    ))
    return EligibilityResultSet(
        filters={
            "rate": rate,
            "branch": _branch_name(branch) if branch else None,
            "degree_level": requested_degree,
            **(
                {"effective_years": requested_years}
                if requested_years else {}
            ),
        },
        evaluations=evaluations,
        members=members,
        facts=selected_facts,
        completeness_verified=completeness_verified,
        authorized_program_count=len(known_programs),
        unevaluated_programs=unevaluated,
        indeterminate_programs=indeterminate,
        provenance={
            "authorized_collection_count": (
                None if allowed_collections is None
                else len(allowed_collections)
            ),
            "authorized_roster_supplied": program_roster is not None,
            "deduplicated_duplicate_count": duplicate_member_count,
        },
    )


def _format_resolution(facts: Sequence[AdmissionFact]) -> str:
    by_program: Dict[Tuple[str, str, str], List[AdmissionFact]] = {}
    for fact in facts:
        key = (fact.program, fact.degree, fact.effective_year)
        by_program.setdefault(key, []).append(fact)

    grouped_variants: Dict[Tuple[str, str, Tuple[Tuple[float, Tuple[str, ...]], ...]], dict] = {}
    for (program, degree, effective_year), program_facts in by_program.items():
        variants = tuple(sorted({
            (fact.min_percentage, fact.branches)
            for fact in program_facts
        }))
        group = grouped_variants.setdefault(
            (degree, effective_year, variants),
            {"programs": [], "facts": [], "variants": variants},
        )
        group["programs"].append(program)
        group["facts"].extend(program_facts)

    parts = []
    for (degree, effective_year, _signature), group in grouped_variants.items():
        variant_keys = group["variants"]
        programs = group["programs"]
        program_facts = group["facts"]
        rates = {key[0] for key in variant_keys}
        branch_sets = {key[1] for key in variant_keys}
        rates_by_branch: Dict[str, set] = {}
        for rate, branches in variant_keys:
            for branch in branches or ("غير محدد",):
                rates_by_branch.setdefault(branch, set()).add(rate)
        rate_conflict = any(len(branch_rates) > 1 for branch_rates in rates_by_branch.values())
        branch_conflict = len(rates) == 1 and len(branch_sets) > 1

        if programs == ["عام"]:
            label = f"كلية {program_facts[0].faculty}"
        elif len(programs) == 1:
            label = f"برنامج {programs[0]}"
        else:
            label = "البرامج " + "، ".join(programs)
        details = degree
        if effective_year:
            details += f"، سنة {effective_year}"
        if details:
            label += f" ({details})"

        variant_parts = []
        for rate, branches in variant_keys:
            branch_text = " و".join(branches) if branches else "فروع غير محددة"
            variant_parts.append(f"{rate:g}% لـ{branch_text}")
        part = f"{label}: " + "، ".join(variant_parts)
        if rate_conflict:
            part += " — المصادر متعارضة في النسبة للفرع نفسه"
        elif branch_conflict:
            part += " — المصادر متعارضة في الفروع المسموح بها"
        parts.append(part)

    sources = sorted({fact.source for fact in facts})
    answer = ". ".join(parts)
    if any("متعارضة" in part for part in parts):
        answer += ". يلزم اعتماد المصدر الرسمي الأحدث من الجامعة"
    if sources:
        answer += ". المصادر: " + "، ".join(sources[:3])
    return answer + "."


class AdmissionCatalog:
    """In-memory, self-refreshing structured view of uploaded admission data."""

    def __init__(self):
        self._by_collection: Dict[str, List[AdmissionFact]] = {}
        self._facts: List[AdmissionFact] = []
        self._search_facts: List[AdmissionFact] = []
        self._index: Optional[np.ndarray] = None

    @property
    def facts(self) -> Tuple[AdmissionFact, ...]:
        return tuple(self._facts)

    def replace_collection(self, collection: str, docs: Sequence[dict], rebuild: bool = True) -> None:
        self._by_collection[collection] = extract_admission_facts(collection, docs)
        if rebuild:
            self.rebuild()

    def remove_collection(self, collection: str, rebuild: bool = True) -> None:
        self._by_collection.pop(collection, None)
        if rebuild:
            self.rebuild()

    def rebuild(
        self,
        vector_for_fact: Optional[Callable[[AdmissionFact], Optional[np.ndarray]]] = None,
    ) -> None:
        self._facts = list(dict.fromkeys(
            fact
            for collection_facts in self._by_collection.values()
            for fact in collection_facts
        ))
        self._search_facts = []
        self._index = None
        if not self._facts or vector_for_fact is None:
            return
        vectors = []
        for fact in self._facts:
            # The legacy semantic cutoff resolver is numeric by definition.
            # Branch-only constraints remain available through ``facts`` for
            # structured eligibility, but must not masquerade as cutoff rows.
            if fact.min_percentage is None:
                continue
            vector = vector_for_fact(fact)
            if vector is None:
                continue
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
            if array.size == 0:
                continue
            self._search_facts.append(fact)
            vectors.append(array)
        if vectors:
            self._index = np.vstack(vectors)

    def resolve(
        self,
        question: str,
        threshold: float = 0.38,
        embed: Callable[[str], np.ndarray] = embed_query,
    ) -> Optional[AdmissionResolution]:
        if (
            not self._facts
            or self._index is None
            or len(self._index) != len(self._search_facts)
        ):
            return None

        question_tokens = set(tokenize(question))
        if question_tokens & _NON_ADMISSION_TOPICS:
            return None
        if not question_tokens & _ADMISSION_INTENT_TOKENS:
            return None

        q_vec = embed(question)
        scores = (self._index @ q_vec).flatten()
        if not len(scores):
            return None
        best_index = int(np.argmax(scores))
        if float(scores[best_index]) < threshold:
            return None

        normalized_question = normalize_arabic(question).lower()
        best_fact = self._search_facts[best_index]
        numeric_facts = [
            fact for fact in self._facts
            if fact.min_percentage is not None
        ]

        faculty_matches: Dict[str, int] = {}
        program_matches: Dict[Tuple[str, str], int] = {}
        for fact in numeric_facts:
            faculty_norm = normalize_arabic(fact.faculty).lower()
            program_norm = normalize_arabic(fact.program).lower()
            faculty_overlap = len(question_tokens & _entity_tokens(fact.faculty))
            program_overlap = len(question_tokens & _entity_tokens(fact.program))
            if faculty_norm and faculty_norm in normalized_question:
                faculty_overlap += 10
            if program_norm and program_norm != normalize_arabic("عام") and program_norm in normalized_question:
                program_overlap += 10
            faculty_matches[fact.faculty] = max(
                faculty_overlap,
                faculty_matches.get(fact.faculty, 0),
            )
            program_key = (fact.faculty, fact.program)
            program_matches[program_key] = max(
                program_overlap,
                program_matches.get(program_key, 0),
            )

        best_faculty, best_faculty_score = max(
            faculty_matches.items(),
            key=lambda item: item[1],
            default=(best_fact.faculty, 0),
        )
        (program_faculty, best_program), best_program_score = max(
            program_matches.items(),
            key=lambda item: item[1],
            default=((best_fact.faculty, best_fact.program), 0),
        )

        if best_faculty_score == 0 and best_program_score == 0:
            return None

        asks_for_faculty = "كليه" in question_tokens and best_faculty_score > 0
        if asks_for_faculty:
            selected = [fact for fact in numeric_facts if fact.faculty == best_faculty]
        elif best_program_score > 0:
            selected = [
                fact for fact in numeric_facts
                if fact.program == best_program and fact.faculty == program_faculty
            ]
        elif best_faculty_score > 0:
            selected = [
                fact for fact in numeric_facts
                if fact.faculty == best_faculty
            ]

        if not selected:
            return None

        requested_degree = ""
        degree_markers = (
            ("بكالوريوس", "بكالوريوس"),
            ("ماجستير", "ماجستير"),
            ("دكتوراه", "دكتوراه"),
            ("دبلوم", "دبلوم"),
            ("دراسات عليا", "ماجستير"),
        )
        for marker, degree in degree_markers:
            if normalize_arabic(marker) in normalized_question:
                requested_degree = normalize_arabic(degree)
                break

        requested_branches = {
            branch
            for marker, branch in (
                ("علمي", "علمي"),
                ("صناعي", "صناعي"),
                ("ادبي", "أدبي"),
                ("شرعي", "شرعي"),
            )
            if marker in question_tokens
        }
        requested_years = set(re.findall(r"20\d{2}", question))

        filtered = selected
        if requested_degree:
            filtered = [
                fact for fact in filtered
                if requested_degree in normalize_arabic(fact.degree).lower()
            ]
        if requested_branches:
            filtered = [
                fact for fact in filtered
                if requested_branches & set(fact.branches)
            ]
        if requested_years:
            filtered = [
                fact for fact in filtered
                if any(year in fact.effective_year for year in requested_years)
            ]
        if (requested_degree or requested_branches or requested_years) and not filtered:
            return AdmissionResolution(
                "توجد للكيان قواعد قبول منظمة، لكن المرحلة أو الفرع أو السنة "
                "المذكورة لا تطابق نطاق تلك القواعد. هذا عدم تطابق قيود، "
                "وليس دليلاً على أن المعلومة غير موجودة.",
                tuple(dict.fromkeys(selected)),
            )

        selected = filtered
        selected = list(dict.fromkeys(selected))
        return AdmissionResolution(_format_resolution(selected), tuple(selected))
