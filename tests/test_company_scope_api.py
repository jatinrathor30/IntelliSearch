from backend.retrieval.scope_filter import (
    extract_query_scope, resolve_company_scope, filter_by_company,
    filter_by_department_applicability, get_source_company,
)

N = "a" * 32 + "_Northwind_Employee_Handbook.pdf"
A = "b" * 32 + "_Northwind_People_Policy_Addendum.pdf"
C = "c" * 32 + "_Cedarline_Analytics_Test_Policy_Handbook.pdf"
U = "d" * 32 + "_company_policy.pdf"
chunks = [
    {"source": N, "text": "Eligible employees may work remotely up to 2 days per week."},
    {"source": A, "text": "For employees assigned to the Product and Engineering groups, remote work is 3 days."},
    {"source": C, "text": "Eligible employees may work remotely up to 2 days per week."},
    {"source": U, "text": "Eligible employees may work remotely up to 2 days per week."},
]

def test_unspecified_company_requires_clarification():
    s = resolve_company_scope(extract_query_scope("Engineering work from home days"), chunks)
    assert s["scope_status"] == "clarification_required"
    assert filter_by_company(chunks, s) == []

def test_explicit_northwind_filters_all_other_sources():
    s = resolve_company_scope(extract_query_scope("Northwind Engineering work from home"), chunks)
    assert s["scope_status"] == "explicit"
    assert {c["source"] for c in filter_by_company(chunks, s)} == {N, A}

def test_explicit_cedarline_excludes_northwind():
    s = resolve_company_scope(extract_query_scope("Cedarline remote work"), chunks)
    assert [c["source"] for c in filter_by_company(chunks, s)] == [C]

def test_multiple_companies_requires_clarification():
    s = resolve_company_scope(extract_query_scope("Compare Northwind and Cedarline"), chunks)
    assert s["scope_status"] == "multiple_requested"

def test_single_known_company_can_be_inferred():
    s = resolve_company_scope(extract_query_scope("Engineering remote work"), chunks[:2])
    assert s["company"] == "northwind"
    assert s["scope_status"] == "single_indexed_company"

def test_unknown_source_prevents_implicit_inference():
    s = resolve_company_scope(extract_query_scope("Engineering remote work"), [chunks[0], chunks[3]])
    assert s["scope_status"] == "clarification_required"

def test_explicit_company_excludes_unknown_source():
    s = resolve_company_scope(extract_query_scope("Northwind remote work"), chunks)
    assert U not in [c["source"] for c in filter_by_company(chunks, s)]

def test_uuid_prefix_and_windows_path():
    assert get_source_company("C:\\docs\\" + N) == "northwind"

def test_engineering_retains_general_and_specific():
    s = resolve_company_scope(extract_query_scope("Northwind Engineering remote work"), chunks)
    result = filter_by_department_applicability(filter_by_company(chunks, s), s)
    assert {c["source"] for c in result} == {N, A}

def test_finance_excludes_engineering_addendum():
    s = resolve_company_scope(extract_query_scope("Northwind Finance remote work"), chunks)
    result = filter_by_department_applicability(filter_by_company(chunks, s), s)
    assert [c["source"] for c in result] == [N]
