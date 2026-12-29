import re
from pathlib import Path


COMPANIES = {
    "northwind": ("northwind",),
    "cedarline": ("cedarline",),
    "northstar": ("northstar",),
}

DEPARTMENTS = {
    "finance": ("finance", "accounting"),
    "engineering": (
        "engineering",
        "software engineering",
    ),
    "product": ("product",),
    "human resources": (
        "human resources",
        "hr department",
    ),
    "it": (
        "it department",
        "information technology",
    ),
    "procurement": ("procurement",),
    "operations": ("operations",),
}


def normalize_text(value: str) -> str:
    """Normalize case and punctuation for matching."""

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).lower()
    ).strip()


def find_entities(
    text: str,
    entity_mapping: dict
) -> set[str]:
    """Find explicitly mentioned entities."""

    normalized = normalize_text(text)

    matches = set()

    for entity, aliases in entity_mapping.items():

        for alias in aliases:

            pattern = (
                r"\b"
                + re.escape(normalize_text(alias))
                + r"\b"
            )

            if re.search(pattern, normalized):
                matches.add(entity)
                break

    return matches


def extract_query_scope(query: str) -> dict:
    """Identify company and department in a question."""

    companies = find_entities(query, COMPANIES)

    departments = find_entities(
        query,
        DEPARTMENTS
    )

    return {
        "company": (
            next(iter(companies))
            if len(companies) == 1
            else None
        ),
        "department": (
            next(iter(departments))
            if len(departments) == 1
            else None
        ),
        "companies": sorted(companies),
        "departments": sorted(departments),
    }


def get_source_company(source: str) -> str | None:
    """Identify company from the indexed filename."""

    filename = Path(
        str(source).replace("\\", "/")
    ).name

    companies = find_entities(
        filename,
        COMPANIES
    )

    if len(companies) == 1:
        return next(iter(companies))

    return None


def filter_by_company(
    chunks: list[dict],
    scope: dict
) -> list[dict]:
    """Keep evidence belonging to the requested company."""

    requested_company = scope.get("company")

    # Questions without an explicit company retain
    # the existing retrieval behaviour.
    if not requested_company:
        return chunks

    return [
        chunk
        for chunk in chunks
        if get_source_company(
            chunk.get("source", "")
        ) == requested_company
    ]