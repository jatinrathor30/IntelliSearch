"""Evidence-grounded remote-work policy interpretation."""
import re
from backend.retrieval.scope_filter import (
    extract_query_scope, extract_document_department_scope,
)

REMOTE_WORK_PATTERN = re.compile(
    r"\b(?:remote[\s-]*work|work(?:ing)?\s+remotely|"
    r"work[\s-]+from[\s-]+home|wfh)\b", re.I
)
DAY_PATTERN = re.compile(
    r"\b(?:up\s+to\s+)?(\d+)\s*(?:working\s+)?days?\s+per\s+week\b", re.I
)
SPECIFIC_RULE_PATTERN = re.compile(
    r"\b(?:employees\s+assigned\s+to|"
    r"(?:for\s+)?[\w\s,&/-]+\s+employees\b|"
    r"employees\s+(?:in|of|from|within)\b|"
    r"(?:for|within)\s+the\s+.+?\b(?:groups?|departments?|teams?)\b)",
    re.I
)
GENERAL_PATTERN = re.compile(
    r"\b(?:eligible\s+employees|all\s+employees|"
    r"employees\s+generally|company[\s-]*wide)\b", re.I
)
APPROVAL_PATTERN = re.compile(
    r"\b(?:prior\s+)?manager\s+approval\b", re.I
)

def is_remote_work_query(query: str) -> bool:
    return bool(REMOTE_WORK_PATTERN.search(query))

def get_text(chunk: dict) -> str:
    return " ".join(str(chunk.get("content") or chunk.get("text") or "").split())

def extract_remote_work_rules(chunks: list[dict]) -> list[dict]:
    rules, seen = [], set()
    for chunk in chunks:
        content = get_text(chunk)
        for statement in re.split(r"(?<=[.!?])\s+|•", content):
            statement = statement.strip()
            if not REMOTE_WORK_PATTERN.search(statement):
                continue
            day = DAY_PATTERN.search(statement)
            if not day:
                continue
            departments = set(extract_document_department_scope(statement))
            specific = bool(departments and SPECIFIC_RULE_PATTERN.search(statement))
            general = bool(not departments and GENERAL_PATTERN.search(statement))
            source = str(chunk.get("source", "Unknown"))
            page = str(chunk.get("page_number", chunk.get("page", "Unknown")))
            key = (source, page, statement.casefold())
            if key in seen:
                continue
            seen.add(key)
            rules.append({
                "value": int(day.group(1)), "statement": statement,
                "source": source, "page": page, "departments": departments,
                "specific": specific, "general": general,
            })
    return rules

def resolve_remote_work_precedence(query: str, chunks: list[dict]) -> dict | None:
    if not is_remote_work_query(query):
        return None
    departments = set(extract_query_scope(query).get("departments", set()))
    if len(departments) != 1:
        return None
    department = next(iter(departments))
    rules = extract_remote_work_rules(chunks)
    # A rule with recognized departments but unclear scope must not be treated as general.
    uncertain = [r for r in rules if not r["specific"] and not r["general"]
                 and (not r["departments"] or department in r["departments"])]
    if uncertain:
        return None
    general = [r for r in rules if r["general"]]
    specific = [r for r in rules if r["specific"] and department in r["departments"]]
    applicable = specific or general
    if not applicable:
        return None
    values = {r["value"] for r in applicable}
    # Do not hide competing rules, including competing general baselines.
    if len(values) != 1 or (specific and len({r["value"] for r in general}) > 1):
        conflicting = applicable if len(values) != 1 else general
        return {"department": department, "mode": "conflict", "rules": conflicting}
    # Multiple differently worded applicable statements may have different conditions.
    # Return None for conservative fallback rather than arbitrarily dropping conditions.
    statements = {r["statement"].casefold() for r in applicable}
    if len(statements) != 1:
        return None
    selected = applicable[0]
    return {
        "department": department, "mode": "specific" if specific else "general",
        "value": selected["value"], "selected": selected,
        "general_rules": general, "specific_rules": specific,
    }

def format_remote_work_precedence(result: dict) -> str:

    if result.get("mode") == "conflict":
        lines = [
            "NUMERICAL CONFLICT",
            "",
            "Multiple applicable remote-work limits were found:"
        ]

        for rule in result["rules"]:
            lines.extend([
                f"- {rule['statement']}",
                f"  Source: {rule['source']}",
                f"  Pages: {rule['page']}",
                f"  Citation: Page {rule['page']}"
            ])

        lines.extend([
            "",
            "Please confirm which rule applies.",
            "Document approval has not been verified."
        ])

        return "\n".join(lines)

    selected = result["selected"]

    if result["mode"] == "specific":
        intro = (
            f"For {result['department'].title()} employees, "
            f"the retrieved department-specific statement gives "
            f"a remote-work limit of up to "
            f"{result['value']} days per week."
        )
    else:
        intro = (
            f"The retrieved general policy states that "
            f"eligible employees may work remotely up to "
            f"{result['value']} days per week."
        )

    return (
        f"{intro}\n\n"
        f"Evidence: {selected['statement']}\n\n"
        f"Source: {selected['source']}\n"
        f"Pages: {selected['page']}\n"
        f"Citation: Page {selected['page']}\n\n"
        "This is a provisional interpretation of the "
        "retrieved document wording; document approval "
        "and authority have not been verified."
    )