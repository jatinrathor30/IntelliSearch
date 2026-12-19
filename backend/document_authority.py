
import json
import re
from datetime import date
from pathlib import Path


AUTHORITY_FILE = Path("data/document_authority.json")

VALID_STATUSES = {
    "Draft",
    "Pending Approval",
    "Approved",
    "Expired"
}


def normalize_filename(source: str) -> str:
    """Remove the UUID prefix added during PDF ingestion."""
    filename = Path(str(source).replace("\\", "/")).name

    return re.sub(
        r"^[a-fA-F0-9]{32}_",
        "",
        filename
    )


def load_authority_config() -> dict:
    """Load document authority and lifecycle settings."""
    if not AUTHORITY_FILE.exists():
        return {}

    try:
        with open(AUTHORITY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (json.JSONDecodeError, OSError):
        return {}


def save_authority_config(config: dict) -> None:
    """Save settings safely using a temporary file."""
    AUTHORITY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = AUTHORITY_FILE.with_name(
        "document_authority_temp.json"
    )

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(AUTHORITY_FILE)


def parse_date(value):
    """Parse an ISO date (YYYY-MM-DD)."""
    if not value:
        return None

    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def get_lifecycle_information(settings: dict) -> dict:
    """
    Calculate the effective lifecycle state.

    A document is eligible only when:
    - Its configured status is Approved.
    - Its effective date is not in the future.
    - Its expiry date has not passed.
    - Its date metadata is valid.
    """

    status = settings.get("status", "Draft")

    effective_date_text = settings.get("effective_date", "")
    expiry_date_text = settings.get("expiry_date", "")

    effective_date = parse_date(effective_date_text)
    expiry_date = parse_date(expiry_date_text)

    today = date.today()

    invalid_effective_date = (
        bool(effective_date_text) and effective_date is None
    )

    invalid_expiry_date = (
        bool(expiry_date_text) and expiry_date is None
    )

    lifecycle_status = status

    if status not in VALID_STATUSES:
        lifecycle_status = "Invalid Status"

    elif invalid_effective_date or invalid_expiry_date:
        lifecycle_status = "Invalid Date Metadata"

    elif status == "Expired":
        lifecycle_status = "Expired"

    elif expiry_date and expiry_date < today:
        lifecycle_status = "Expired"

    elif effective_date and effective_date > today:
        lifecycle_status = "Scheduled"

    eligible = (
        lifecycle_status == "Approved"
        and status == "Approved"
    )

    return {
        "lifecycle_status": lifecycle_status,
        "is_eligible_for_authority": eligible
    }


def get_document_records(metadata: list) -> list:
    """Return one lifecycle and authority record per indexed PDF."""

    config = load_authority_config()
    documents = {}

    for item in metadata:

        source = item.get("source")

        if not source:
            continue

        if source not in documents:

            settings = config.get(source, {})

            document = {
                "source": source,
                "display_name": normalize_filename(source),
                "chunks": 0,

                # Existing authority settings
                "authority_label": settings.get(
                    "authority_label",
                    "Unclassified"
                ),

                "priority": settings.get("priority", 100),

                # New lifecycle settings
                "status": settings.get("status", "Draft"),
                "version": settings.get("version", "1.0"),

                "effective_date": settings.get(
                    "effective_date", ""
                ),

                "expiry_date": settings.get(
                    "expiry_date", ""
                ),

                "approved_by": settings.get(
                    "approved_by", ""
                )
            }

            document.update(
                get_lifecycle_information(document)
            )

            documents[source] = document

        documents[source]["chunks"] += 1

    return sorted(
        documents.values(),
        key=lambda item: item["display_name"].lower()
    )


def update_document_authority(
    source: str,
    authority_label: str,
    priority: int,
    status: str = "Draft",
    version: str = "1.0",
    effective_date: str = "",
    expiry_date: str = "",
    approved_by: str = ""
) -> dict:
    """Update authority and lifecycle settings for one indexed PDF."""

    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status. Allowed values: {sorted(VALID_STATUSES)}"
        )

    if effective_date and parse_date(effective_date) is None:
        raise ValueError(
            "Effective date must use YYYY-MM-DD format."
        )

    if expiry_date and parse_date(expiry_date) is None:
        raise ValueError(
            "Expiry date must use YYYY-MM-DD format."
        )

    if (
        effective_date
        and expiry_date
        and parse_date(expiry_date) < parse_date(effective_date)
    ):
        raise ValueError(
            "Expiry date cannot be earlier than effective date."
        )

    config = load_authority_config()

    config[source] = {
        "authority_label": authority_label,
        "priority": priority,
        "status": status,
        "version": version,
        "effective_date": effective_date,
        "expiry_date": expiry_date,
        "approved_by": approved_by
    }

    save_authority_config(config)

    return config[source]


def build_authority_recommendation(
    answer: str,
    metadata: list
) -> dict | None:
    """
    Recommend the highest-priority eligible document
    among documents identified in the conflict report.
    """

    source_names = re.findall(
        r"Source:\s*(.*?)\s+Pages:",
        answer,
        flags=re.IGNORECASE
    )

    if len(source_names) < 2:
        return None

    documents = get_document_records(metadata)

    document_lookup = {
        item["display_name"].lower(): item
        for item in documents
    }

    candidates = []

    for source_name in source_names:

        document = document_lookup.get(
            normalize_filename(source_name.strip()).lower()
        )

        if document and document not in candidates:
            candidates.append(document)

    if len(candidates) < 2:
        return None

    eligible_candidates = [
        document
        for document in candidates
        if document["is_eligible_for_authority"]
    ]

    excluded_candidates = [
        document
        for document in candidates
        if not document["is_eligible_for_authority"]
    ]

    if not eligible_candidates:
        return {
            "status": "no_eligible_document",
            "message": (
                "No conflicting document is currently eligible "
                "for an authority-based recommendation. "
                "Approve a valid document or review its lifecycle dates."
            ),
            "candidates": candidates,
            "excluded_candidates": excluded_candidates,
            "notice": (
                "Draft, pending, expired, scheduled, or invalid "
                "documents cannot be selected as authoritative."
            )
        }

    # Lower priority number means higher authority.
    eligible_candidates.sort(
        key=lambda item: item["priority"]
    )

    best_priority = eligible_candidates[0]["priority"]

    best_candidates = [
        item
        for item in eligible_candidates
        if item["priority"] == best_priority
    ]

    if len(best_candidates) != 1:
        return {
            "status": "ambiguous",
            "message": (
                "Multiple approved documents share the highest "
                "configured authority priority. No unique "
                "recommendation can be made."
            ),
            "candidates": eligible_candidates,
            "excluded_candidates": excluded_candidates
        }

    recommended = best_candidates[0]

    return {
        "status": "recommended",
        "message": (
            "This document is approved, currently effective, "
            "and has the highest configured authority among "
            "the eligible conflicting documents."
        ),
        "recommended_document": recommended["display_name"],
        "authority_label": recommended["authority_label"],
        "priority": recommended["priority"],
        "status": recommended["lifecycle_status"],
        "version": recommended["version"],
        "effective_date": recommended["effective_date"],
        "expiry_date": recommended["expiry_date"],
        "approved_by": recommended["approved_by"],
        "candidates": eligible_candidates,
        "excluded_candidates": excluded_candidates,
        "notice": (
            "This recommendation uses configured approval status, "
            "validity dates, and priority. It does not independently "
            "verify the authenticity of the approval."
        )
    }
