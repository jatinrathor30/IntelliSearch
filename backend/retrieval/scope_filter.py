import re
from pathlib import Path


COMPANIES = {
    "northwind": ("northwind",),
    "cedarline": ("cedarline",),
    "northstar": ("northstar",),
}

DEPARTMENTS = {
    "finance": ("finance", "accounting"),
    "engineering": ("engineering", "software engineering"),
    "product": ("product",),
    "human resources": ("human resources", "hr department"),
    "it": ("it department", "information technology"),
    "procurement": ("procurement",),
    "operations": ("operations",),
}


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def find_entities(text: str, entity_mapping: dict) -> set[str]:
    normalized = normalize_text(text)
    matches = set()
    for entity, aliases in entity_mapping.items():
        for alias in aliases:
            pattern = r"\b" + re.escape(normalize_text(alias)) + r"\b"
            if re.search(pattern, normalized):
                matches.add(entity)
                break
    return matches


def extract_query_scope(query: str) -> dict:
    companies = find_entities(query, COMPANIES)
    departments = find_entities(query, DEPARTMENTS)
    return {
        "company": next(iter(companies)) if len(companies) == 1 else None,
        "department": next(iter(departments)) if len(departments) == 1 else None,
        "companies": sorted(companies),
        "departments": sorted(departments),
    }


def get_source_company(source: str) -> str | None:
    filename = Path(str(source).replace("\\", "/")).name
    # UUID prefixes are storage identifiers, not company names.
    filename = re.sub(r"^[a-fA-F0-9]{32}_", "", filename)
    companies = find_entities(filename, COMPANIES)
    return next(iter(companies)) if len(companies) == 1 else None


def get_indexed_company_scope(metadata: list[dict]) -> dict:
    """Return known companies and sources whose ownership is not configured."""
    companies = set()
    unknown_sources = set()
    for item in metadata:
        source = item.get("source", "")
        company = get_source_company(source)
        if company:
            companies.add(company)
        elif source:
            unknown_sources.add(source)
    return {
        "companies": sorted(companies),
        "unknown_sources": sorted(unknown_sources),
    }


def resolve_company_scope(query_scope: dict, metadata: list[dict]) -> dict:
    """Fail closed when a company cannot safely be selected."""
    scope = dict(query_scope)
    inventory = get_indexed_company_scope(metadata)
    scope["available_companies"] = inventory["companies"]
    scope["has_unclassified_sources"] = bool(inventory["unknown_sources"])
    if len(scope.get("companies", [])) > 1:
        scope["scope_status"] = "multiple_requested"
    elif scope.get("company"):
        scope["scope_status"] = "explicit"
    elif len(inventory["companies"]) == 1 and not inventory["unknown_sources"]:
        scope["company"] = inventory["companies"][0]
        scope["scope_status"] = "single_indexed_company"
    else:
        scope["scope_status"] = "clarification_required"
    return scope


def filter_by_company(chunks: list[dict], scope: dict) -> list[dict]:
    """Fail closed: never pass cross-company or unknown-company evidence."""
    requested_company = scope.get("company")
    if not requested_company:
        return []
    return [
        chunk for chunk in chunks
        if get_source_company(chunk.get("source", "")) == requested_company
    ]


def get_chunk_text(chunk):
    return chunk.get("text") or chunk.get("content") or ""


def extract_document_department_scope(text):
    """Detect explicit document-level department restrictions."""
    text = re.sub(r"\s+", " ", text.lower())
    patterns = [
        r"\b(?:this\s+)?(?:addendum|policy|document|standard)?\s*"
        r"(?:applies|is applicable)\s+only\s+to\s+([^.;]+)",
        r"\b(?:for\s+)?employees\s+assigned\s+to\s+(?:the\s+)?"
        r"([^.;]+?)\s+(?:groups?|departments?)\b",
    ]
    departments = set()
    for pattern in patterns:
        for match in re.findall(pattern, text):
            departments.update(find_entities(match, DEPARTMENTS))
    return departments


def filter_by_department_applicability(chunks, query_scope):
    """Keep general evidence and matching department-specific documents."""
    requested_departments = query_scope.get("departments", set())
    if len(requested_departments) != 1:
        return chunks
    requested_department = next(iter(requested_departments))
    document_scopes = {}
    for chunk in chunks:
        source = chunk.get("source", "")
        detected = extract_document_department_scope(get_chunk_text(chunk))
        if detected:
            document_scopes.setdefault(source, set()).update(detected)
    filtered = []
    for chunk in chunks:
        source = chunk.get("source", "")
        applicable = document_scopes.get(source, set())
        if not applicable or requested_department in applicable:
            filtered.append(chunk)
    return filtered
