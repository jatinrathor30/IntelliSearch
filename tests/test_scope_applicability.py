from backend.retrieval.scope_filter import (
    extract_query_scope,
    extract_document_department_scope,
    filter_by_department_applicability,
)
ADDENDUM = "Northwind_People_Policy_Addendum_Test.pdf"
HANDBOOK = "Northwind_Employee_Handbook_Test.pdf"


def make_chunks():
    return [
        {
            "source": ADDENDUM,
            "page_number": 1,
            "text": (
                "Product and Engineering employees may work "
                "remotely up to 3 days per week."
            ),
        },
        {
            "source": ADDENDUM,
            "page_number": 2,
            "text": (
                "This addendum applies only to Product "
                "and Engineering employees."
            ),
        },
        {
            "source": HANDBOOK,
            "page_number": 1,
            "text": (
                "Eligible employees may work remotely "
                "up to 2 days per week."
            ),
        },
    ]


def get_sources(results):
    return {chunk["source"] for chunk in results}


def test_finance_excludes_restricted_addendum():
    scope = extract_query_scope(
        "How many remote-work days are available "
        "to a Northwind employee in Finance?"
    )

    results = filter_by_department_applicability(
        make_chunks(),
        scope,
    )

    assert get_sources(results) == {HANDBOOK}


def test_engineering_retains_addendum():
    scope = extract_query_scope(
        "How many remote-work days are available "
        "to a Northwind employee in Engineering?"
    )

    results = filter_by_department_applicability(
        make_chunks(),
        scope,
    )

    assert get_sources(results) == {ADDENDUM, HANDBOOK}


def test_product_retains_addendum():
    scope = extract_query_scope(
        "How many remote-work days are available "
        "to a Northwind employee in Product?"
    )

    results = filter_by_department_applicability(
        make_chunks(),
        scope,
    )

    assert get_sources(results) == {ADDENDUM, HANDBOOK}


def test_unknown_department_preserves_evidence():
    scope = extract_query_scope(
        "What is the Northwind remote-work policy?"
    )

    results = filter_by_department_applicability(
        make_chunks(),
        scope,
    )

    assert get_sources(results) == {ADDENDUM, HANDBOOK}


def test_finance_approver_is_not_applicability():
    scope = extract_query_scope(
        "Remote-work days for a Northwind "
        "employee in Finance"
    )

    chunks = [
        {
            "source": "general_policy.pdf",
            "text": (
                "Claims above INR 12,000 require "
                "approval from Finance."
            ),
        }
    ]

    results = filter_by_department_applicability(
        chunks,
        scope,
    )

    assert len(results) == 1

    from backend.retrieval.scope_filter import (
    extract_document_department_scope,
)


NORTHWIND_ADDENDUM_TEXT = """
For employees assigned to the Product and Engineering groups,
the remote-work limit is up to 3 days per week
with manager approval.

For Product and Engineering employees,
annual leave entitlement is 23 working days.

Claims above INR 12,000 require approval from both
the Department Manager and Finance.
"""

NORTHWIND_HANDBOOK_TEXT = """
Eligible employees may work remotely up to
2 days per week with prior manager approval.
"""


def test_real_northwind_addendum_scope():
    """
    Reproduce the actual wording retrieved
    from Northwind People Policy Addendum.
    """

    result = extract_document_department_scope(
        NORTHWIND_ADDENDUM_TEXT
    )

    assert result == {"product", "engineering"}


def test_real_northwind_finance_excludes_addendum():
    """
    Finance employees must not receive
    Product/Engineering-specific policy.
    """

    chunks = [
        {
            "source": "Northwind_People_Policy_Addendum_Test.pdf",
            "content": NORTHWIND_ADDENDUM_TEXT,
            "page_number": 1,
        },
        {
            "source": "Northwind_Employee_Handbook_Test.pdf",
            "content": NORTHWIND_HANDBOOK_TEXT,
            "page_number": 1,
        },
    ]

    scope = {"departments": ["finance"]}

    result = filter_by_department_applicability(
        chunks,
        scope
    )

    assert len(result) == 1

    assert result[0]["source"] == (
        "Northwind_Employee_Handbook_Test.pdf"
    )


def test_real_northwind_engineering_retains_addendum():

    chunks = [
        {
            "source": "Northwind_People_Policy_Addendum_Test.pdf",
            "content": NORTHWIND_ADDENDUM_TEXT,
            "page_number": 1,
        },
        {
            "source": "Northwind_Employee_Handbook_Test.pdf",
            "content": NORTHWIND_HANDBOOK_TEXT,
            "page_number": 1,
        },
    ]

    scope = {"departments": ["engineering"]}

    result = filter_by_department_applicability(
        chunks,
        scope
    )

    assert len(result) == 2


def test_truncated_department_name_is_not_invented():

    result = extract_document_department_scope(
        "This addendum applies only to Produc"
    )

    assert result == set()


def test_general_handbook_has_no_department_restriction():

    result = extract_document_department_scope(
        NORTHWIND_HANDBOOK_TEXT
    )

    assert result == set()