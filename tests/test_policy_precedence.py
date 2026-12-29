from backend.retrieval.policy_precedence import (
    extract_remote_work_rules,
    resolve_remote_work_precedence,
    format_remote_work_precedence,
)


HANDBOOK = {
    "source": "Northwind_Employee_Handbook_Test.pdf",
    "page_number": 1,
    "content": (
        "Eligible employees may work remotely up to "
        "2 days per week with prior manager approval."
    ),
}

ADDENDUM = {
    "source": "Northwind_People_Policy_Addendum_Test.pdf",
    "page_number": 1,
    "content": (
        "For employees assigned to the Product and "
        "Engineering groups, the remote-work limit is "
        "up to 3 days per week with manager approval."
    ),
}


def test_extract_general_remote_work_rule():

    rules = extract_remote_work_rules([HANDBOOK])

    assert len(rules) == 1
    assert rules[0]["value"] == 2
    assert rules[0]["specific"] is False


def test_extract_specific_remote_work_rule():

    rules = extract_remote_work_rules([ADDENDUM])

    assert len(rules) == 1
    assert rules[0]["value"] == 3
    assert rules[0]["specific"] is True
    assert "engineering" in rules[0]["departments"]
    assert "product" in rules[0]["departments"]


def test_engineering_specific_override():

    result = resolve_remote_work_precedence(
        "How many remote-work days are available "
        "to a Northwind employee in Engineering?",
        [HANDBOOK, ADDENDUM],
    )

    assert result is not None
    assert result["value"] == 3
    assert result["department"] == "engineering"


def test_product_specific_override():

    result = resolve_remote_work_precedence(
        "How many remote-work days are available "
        "to a Northwind employee in Product?",
        [HANDBOOK, ADDENDUM],
    )

    assert result is not None
    assert result["value"] == 3


def test_finance_does_not_apply_override():

    result = resolve_remote_work_precedence(
        "How many remote-work days are available "
        "to a Northwind employee in Finance?",
        [HANDBOOK, ADDENDUM],
    )

    # Finance must not select the Engineering rule.
    # Existing answer-generation logic remains responsible
    # for the general handbook answer.
    assert result["mode"] == "general"
    assert result["value"] == 2
    assert "Handbook" in result["selected"]["source"]


def test_no_department_does_not_assume_override():

    result = resolve_remote_work_precedence(
        "How many remote-work days are available?",
        [HANDBOOK, ADDENDUM],
    )

    assert result is None


def test_competing_specific_rules_are_not_resolved():

    competing = {
        "source": "Northwind_Engineering_Policy.pdf",
        "page_number": 2,
        "content": (
            "For employees assigned to the Engineering "
            "groups, the remote-work limit is up to "
            "4 days per week with manager approval."
        ),
    }

    result = resolve_remote_work_precedence(
        "What is the remote-work allowance "
        "for Engineering employees?",
        [HANDBOOK, ADDENDUM, competing],
    )

    assert result["mode"] == "conflict"

    values = {
    rule["value"] for rule in result["rules"]
    }

    assert values == {3, 4}


def test_unrelated_policy_does_not_override():

    unrelated = {
        "source": "Northwind_Procurement_Policy.pdf",
        "page_number": 2,
        "content": (
            "Employees may receive reimbursement "
            "up to 5 days per week."
        ),
    }

    result = resolve_remote_work_precedence(
        "What is the remote-work allowance "
        "for Engineering employees?",
        [HANDBOOK, unrelated],
    )

    assert result["mode"] == "general"
    assert result["value"] == 2

    assert "Procurement" not in result["selected"]["source"]


def test_manager_approval_preserved():

    result = resolve_remote_work_precedence(
        "What is the remote-work allowance "
        "for Engineering employees?",
        [HANDBOOK, ADDENDUM],
    )

    answer = format_remote_work_precedence(result)

    assert "manager approval" in answer.lower()


def test_correct_citation():

    result = resolve_remote_work_precedence(
        "What is the remote-work allowance "
        "for Engineering employees?",
        [HANDBOOK, ADDENDUM],
    )

    answer = format_remote_work_precedence(result)

    assert (
        "Northwind_People_Policy_Addendum_Test.pdf"
        in answer
    )
    assert "Citation: Page 1" in answer

def test_duplicate_chunks_do_not_create_conflict():

    result = resolve_remote_work_precedence(
        "What is the remote-work allowance "
        "for Engineering employees?",
        [HANDBOOK, ADDENDUM, ADDENDUM],
    )

    assert result is not None
    assert result["value"] == 3


def test_non_remote_query_is_ignored():

    result = resolve_remote_work_precedence(
        "What is the annual leave entitlement "
        "for Engineering employees?",
        [HANDBOOK, ADDENDUM],
    )

    assert result is None