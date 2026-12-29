"""Regression tests for chunk-boundary and general-only remote-work policies."""
import pytest
from backend.retrieval.policy_precedence import (
    extract_remote_work_rules, resolve_remote_work_precedence,
    format_remote_work_precedence,
)

HANDBOOK = "86cf8dbd94254557959cde369c605b54_Northwind_Employee_Handbook_Test.pdf"
ADDENDUM = "3295a3e36018413caf838436bfb911c0_Northwind_People_Policy_Addendum_Test.pdf"
GENERAL = "Eligible employees may work remotely up to 2 days per week with prior manager approval."
SPECIFIC = ("employees assigned to the Product and Engineering groups, the remote-work limit "
            "is up to 3 days per week with manager approval.")

def chunk(text, source=HANDBOOK, page=1, key="text"):
    return {key: text, "source": source, "page_number": page}

def query(department):
    return f"What is the maximum number of work from home days per week for Northwind {department} employees?"

def test_clipped_specific_statement():
    rules = extract_remote_work_rules([chunk(SPECIFIC, ADDENDUM)])
    assert len(rules) == 1
    assert rules[0]["specific"] is True
    assert {"product", "engineering"} <= rules[0]["departments"]

@pytest.mark.parametrize("department", ["Product", "Engineering"])
def test_specific_precedence(department):
    result = resolve_remote_work_precedence(query(department), [
        chunk(GENERAL), chunk(SPECIFIC, ADDENDUM)
    ])
    assert result["mode"] == "specific"
    assert result["value"] == 3
    answer = format_remote_work_precedence(result)
    assert "3 days per week" in answer
    assert "with manager approval" in answer
    assert ADDENDUM in answer and "Page 1" in answer
    assert "provisional" in answer

def test_finance_general_only():
    result = resolve_remote_work_precedence(query("Finance"), [
        chunk("Unrelated learning reimbursement INR 18,000.", page=2),
        chunk(GENERAL),
    ])
    assert result["mode"] == "general"
    answer = format_remote_work_precedence(result)
    assert "2 days per week" in answer
    assert "prior manager approval" in answer
    assert HANDBOOK in answer and "Page 1" in answer
    assert ADDENDUM not in answer
    assert "provisional" in answer

def test_finance_ignores_other_department_specific():
    result = resolve_remote_work_precedence(query("Finance"), [
        chunk(SPECIFIC, ADDENDUM), chunk(GENERAL)
    ])
    assert result["value"] == 2

def test_conflicting_specific_values():
    other = SPECIFIC.replace("3 days", "4 days")
    result = resolve_remote_work_precedence(query("Product"), [
        chunk(SPECIFIC, ADDENDUM), chunk(other, "other.pdf")
    ])
    assert result["mode"] == "conflict"
    answer = format_remote_work_precedence(result)
    assert "3 days" in answer and "4 days" in answer
    assert "Page 1" in answer

def test_competing_general_baselines():
    other = GENERAL.replace("2 days", "4 days")
    result = resolve_remote_work_precedence(query("Product"), [
        chunk(SPECIFIC, ADDENDUM), chunk(GENERAL), chunk(other, "other.pdf")
    ])
    assert result["mode"] == "conflict"
    answer = format_remote_work_precedence(result)
    assert "2 days" in answer and "4 days" in answer

def test_duplicate_evidence():
    result = resolve_remote_work_precedence(query("Product"), [
        chunk(SPECIFIC, ADDENDUM), chunk(SPECIFIC, ADDENDUM, key="content")
    ])
    assert result["value"] == 3

def test_no_evidence_returns_none():
    assert resolve_remote_work_precedence(query("Finance"), []) is None

def test_ambiguous_departments_returns_none():
    q = "How many work from home days for Northwind Product and Engineering employees?"
    assert resolve_remote_work_precedence(q, [chunk(SPECIFIC, ADDENDUM)]) is None

def test_unknown_applicability_does_not_become_general():
    unknown = "Employees may work remotely up to 5 days per week."
    assert resolve_remote_work_precedence(query("Finance"), [
        chunk(unknown), chunk(GENERAL)
    ]) is None

def test_different_conditions_same_value_not_silently_dropped():
    other = GENERAL.replace("prior manager approval", "written manager approval")
    assert resolve_remote_work_precedence(query("Finance"), [
        chunk(GENERAL), chunk(other, "other.pdf")
    ]) is None

def test_content_field_supported():
    result = resolve_remote_work_precedence(query("Finance"), [
        chunk(GENERAL, key="content")
    ])
    assert result["value"] == 2
