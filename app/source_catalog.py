"""Content-free capability hints for authorized RAG collections.

Legacy collections do not always carry v2 metadata.  A planner that sees only
their names cannot reliably choose between, for example, institutional profile
facts and faculty staff records.  These hints describe *where classes of
answers may live*; they contain no university facts, never expand RBAC, and
remain soft retrieval preferences.
"""

from __future__ import annotations

from typing import Any, Iterable


COLLECTION_CAPABILITIES: dict[str, dict[str, Any]] = {
    "academic_calendar_and_current_status": {
        "description": (
            "Academic calendar, dated registration periods, semesters, "
            "holidays, and explicitly indexed current-status notices."
        ),
        "domains": ["deadlines", "procedures"],
    },
    "academic_programs": {
        "description": (
            "Degree programmes, majors, tracks, programme-faculty relations, "
            "study levels, admission cutoffs, eligible school branches, and "
            "programme-specific attributes."
        ),
        "domains": ["programs", "faculties", "admissions", "fees"],
    },
    "academic_regulations": {
        "description": (
            "Academic rules and policies such as attendance, grading, study "
            "load, withdrawal, transfer, progression, and graduation."
        ),
        "domains": ["procedures", "admissions", "documents"],
    },
    "admissions_and_registration": {
        "description": (
            "New-student admission and registration requirements, documents, "
            "application procedures, official forms/links, and deadlines."
        ),
        "domains": ["admissions", "procedures", "documents", "deadlines"],
    },
    "centers_and_deanships": {
        "description": (
            "University centers and deanships, their responsibilities, "
            "services, units, and service-level contact information."
        ),
        "domains": ["faculties", "procedures", "contacts", "people"],
    },
    "contacts_and_staff": {
        "description": (
            "Named university staff and faculty leadership such as deans, "
            "department heads, roles, organizational units, email, and phone."
        ),
        "domains": ["people", "contacts", "faculties"],
    },
    "elearning": {
        "description": (
            "E-learning platforms, account access, course-system usage, and "
            "related support procedures."
        ),
        "domains": ["account_access", "procedures", "contacts"],
    },
    "faculties": {
        "description": (
            "Faculty and department profiles, faculty structure, programme "
            "lists, official faculty pages, and faculty-level information."
        ),
        "domains": ["faculties", "programs", "contacts"],
    },
    "fees_and_payments": {
        "description": (
            "Tuition and service fees, currencies, payment methods, fixed "
            "charges, refunds, and payment policies."
        ),
        "domains": ["fees", "procedures"],
    },
    "official_program_and_faculty_materials": {
        "description": (
            "Official programme and faculty pages/materials, study plans, "
            "programme documents, and canonical source links."
        ),
        "domains": ["programs", "faculties", "documents"],
    },
    "scholarships": {
        "description": (
            "Scholarship names, eligibility, award rates, exemptions, "
            "application requirements, and retention conditions."
        ),
        "domains": ["scholarships", "fees", "admissions"],
    },
    "student_services_and_documents": {
        "description": (
            "Student services, certificates and documents, request forms, "
            "issuance procedures, and responsible service contacts."
        ),
        "domains": ["documents", "procedures", "contacts"],
    },
    "university_profile": {
        "description": (
            "Institution-wide identity, history, legal/institution type, "
            "university-level governance and leadership such as the president."
        ),
        "domains": ["general", "people", "contacts"],
    },
}


def enrich_source_catalog(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge safe capability hints into already-authorized catalog entries.

    The caller decides which collections are authorized.  This function only
    annotates those entries and never introduces a collection that was absent.
    """
    enriched: list[dict[str, Any]] = []
    for raw in entries:
        item = dict(raw)
        collection = str(item.get("collection") or "").strip()
        hint = COLLECTION_CAPABILITIES.get(collection, {})
        observed_domains = {
            str(value).strip()
            for value in (item.get("domains") or [])
            if str(value).strip()
        }
        observed_domains.update(hint.get("domains") or [])
        item["domains"] = sorted(observed_domains)
        item["record_types"] = sorted({
            str(value).strip()
            for value in (item.get("record_types") or [])
            if str(value).strip()
        })
        item["metadata_fields"] = sorted({
            str(value).strip()
            for value in (item.get("metadata_fields") or [])
            if str(value).strip()
        })
        if hint.get("description"):
            item["description"] = str(hint["description"])
        enriched.append(item)
    return enriched


__all__ = ["COLLECTION_CAPABILITIES", "enrich_source_catalog"]
