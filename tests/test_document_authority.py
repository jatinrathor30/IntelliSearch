import json
from datetime import date, timedelta

import pytest

import backend.document_authority as authority


@pytest.fixture
def authority_file(tmp_path, monkeypatch):
    """Give every test an isolated authority configuration file."""
    path = tmp_path / "document_authority.json"
    monkeypatch.setattr(authority, "AUTHORITY_FILE", path)
    return path


@pytest.fixture
def sample_sources():
    return {
        "company": "a" * 32 + "_company_policy.pdf",
        "handbook": "b" * 32 + "_employee_handbook.pdf",
        "cedarline": "c" * 32 + "_cedarline_policy.pdf",
    }


def save_settings(source, **overrides):
    settings = {
        "authority_label": "Official Policy",
        "priority": 1,
        "status": "Approved",
        "version": "1.0",
        "effective_date": (date.today() - timedelta(days=30)).isoformat(),
        "expiry_date": (date.today() + timedelta(days=30)).isoformat(),
        "approved_by": "Test Approver",
    }
    settings.update(overrides)
    config = authority.load_authority_config()
    config[source] = settings
    authority.save_authority_config(config)
    return settings


def conflict_report(*documents):
    """Build the conflict-report format consumed by the parser."""
    blocks = []
    for index, (filename, value, pages) in enumerate(documents, start=1):
        blocks.append(
            f"Document {index}:\n"
            f"Answer: {value}\n"
            f"Source: {filename}\n"
            f"Pages: {pages}"
        )
    return (
        "NUMERICAL CONFLICT\n\n"
        "Different monetary values were found.\n\n"
        + "\n\n".join(blocks)
    )


def test_normalize_filename_removes_uuid_prefix():
    source = "a" * 32 + "_policy handbook.pdf"
    assert authority.normalize_filename(source) == "policy handbook.pdf"


def test_load_missing_or_invalid_config_returns_empty_dict(authority_file):
    assert authority.load_authority_config() == {}

    authority_file.write_text("{not valid json", encoding="utf-8")
    assert authority.load_authority_config() == {}


def test_save_and_load_authority_config(authority_file):
    expected = {"document.pdf": {"status": "Approved", "priority": 1}}

    authority.save_authority_config(expected)

    assert authority.load_authority_config() == expected
    assert authority_file.exists()


@pytest.mark.parametrize(
    ("status", "expected_lifecycle", "expected_eligible"),
    [
        ("Draft", "Draft", False),
        ("Pending Approval", "Pending Approval", False),
        ("Approved", "Approved", True),
        ("Expired", "Expired", False),
    ],
)
def test_lifecycle_for_configured_statuses(
    status, expected_lifecycle, expected_eligible
):
    result = authority.get_lifecycle_information({"status": status})

    assert result["lifecycle_status"] == expected_lifecycle
    assert result["is_eligible_for_authority"] is expected_eligible


def test_expired_date_makes_approved_document_ineligible():
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    result = authority.get_lifecycle_information(
        {"status": "Approved", "expiry_date": yesterday}
    )

    assert result == {
        "lifecycle_status": "Expired",
        "is_eligible_for_authority": False,
    }


def test_future_effective_date_is_scheduled_and_ineligible():
    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    result = authority.get_lifecycle_information(
        {"status": "Approved", "effective_date": tomorrow}
    )

    assert result["lifecycle_status"] == "Scheduled"
    assert result["is_eligible_for_authority"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("effective_date", "16-12-2026"),
        ("expiry_date", "not-a-date"),
    ],
)
def test_invalid_date_metadata_is_ineligible(field, value):
    result = authority.get_lifecycle_information(
        {"status": "Approved", field: value}
    )

    assert result["lifecycle_status"] == "Invalid Date Metadata"
    assert result["is_eligible_for_authority"] is False


def test_invalid_status_is_ineligible():
    result = authority.get_lifecycle_information({"status": "Published"})

    assert result["lifecycle_status"] == "Invalid Status"
    assert result["is_eligible_for_authority"] is False


def test_get_document_records_deduplicates_chunks(
    authority_file, sample_sources
):
    source = sample_sources["company"]
    save_settings(source, priority=3)

    metadata = [
        {"source": source, "text": "chunk one"},
        {"source": source, "text": "chunk two"},
        {"source": sample_sources["handbook"], "text": "another doc"},
    ]

    records = authority.get_document_records(metadata)

    assert len(records) == 2
    company = next(
        item for item in records if item["source"] == source
    )
    assert company["display_name"] == "company_policy.pdf"
    assert company["chunks"] == 2
    assert company["priority"] == 3
    assert company["is_eligible_for_authority"] is True


def test_update_rejects_unknown_status(authority_file):
    with pytest.raises(ValueError, match="Invalid status"):
        authority.update_document_authority(
            source="document.pdf",
            authority_label="Policy",
            priority=1,
            status="Published",
        )


@pytest.mark.parametrize(
    ("effective_date", "expiry_date", "message"),
    [
        ("16-12-2026", "", "Effective date"),
        ("", "not-a-date", "Expiry date"),
        ("2027-01-01", "2026-12-31", "cannot be earlier"),
    ],
)
def test_update_rejects_invalid_dates(
    authority_file, effective_date, expiry_date, message
):
    with pytest.raises(ValueError, match=message):
        authority.update_document_authority(
            source="document.pdf",
            authority_label="Policy",
            priority=1,
            status="Approved",
            effective_date=effective_date,
            expiry_date=expiry_date,
            approved_by="Test Approver",
        )


def test_recommendation_selects_unique_highest_priority(
    authority_file, sample_sources
):
    company = sample_sources["company"]
    handbook = sample_sources["handbook"]
    cedarline = sample_sources["cedarline"]

    save_settings(company, priority=3, authority_label="Internal Policy")
    save_settings(handbook, priority=2, authority_label="Employee Handbook")
    save_settings(cedarline, priority=1, status="Draft")

    metadata = [{"source": source} for source in (company, handbook, cedarline)]
    answer = conflict_report(
        ("company_policy.pdf", "INR 20,000", "4"),
        ("employee_handbook.pdf", "INR 25,000", "2"),
        ("cedarline_policy.pdf", "INR 30,000", "3"),
    )

    result = authority.build_authority_recommendation(answer, metadata)

    assert result["status"] == "Approved"
    assert result["recommended_document"] == "employee_handbook.pdf"
    assert result["priority"] == 2
    assert [item["display_name"] for item in result["excluded_candidates"]] == [
        "cedarline_policy.pdf"
    ]


def test_recommendation_is_ambiguous_for_equal_highest_priority(
    authority_file, sample_sources
):
    company = sample_sources["company"]
    handbook = sample_sources["handbook"]
    cedarline = sample_sources["cedarline"]

    save_settings(company, priority=2)
    save_settings(handbook, priority=2)
    save_settings(cedarline, priority=1, status="Draft")

    metadata = [{"source": source} for source in (company, handbook, cedarline)]
    answer = conflict_report(
        ("company_policy.pdf", "INR 20,000", "4"),
        ("employee_handbook.pdf", "INR 25,000", "2"),
        ("cedarline_policy.pdf", "INR 30,000", "3"),
    )

    result = authority.build_authority_recommendation(answer, metadata)

    assert result["status"] == "ambiguous"
    assert len(result["candidates"]) == 2
    assert {
        item["display_name"] for item in result["candidates"]
    } == {"company_policy.pdf", "employee_handbook.pdf"}
    assert result["excluded_candidates"][0]["display_name"] == "cedarline_policy.pdf"


def test_recommendation_returns_no_eligible_document(
    authority_file, sample_sources
):
    company = sample_sources["company"]
    handbook = sample_sources["handbook"]

    save_settings(company, status="Draft", priority=1)
    save_settings(handbook, status="Expired", priority=2)

    metadata = [{"source": company}, {"source": handbook}]
    answer = conflict_report(
        ("company_policy.pdf", "INR 20,000", "4"),
        ("employee_handbook.pdf", "INR 25,000", "2"),
    )

    result = authority.build_authority_recommendation(answer, metadata)

    assert result["status"] == "no_eligible_document"
    assert len(result["excluded_candidates"]) == 2


def test_recommendation_returns_none_when_not_a_multi_document_conflict(
    authority_file, sample_sources
):
    source = sample_sources["company"]
    save_settings(source)

    metadata = [{"source": source}]
    answer = "Answer: INR 20,000\nSource: company_policy.pdf Pages: 4"

    assert authority.build_authority_recommendation(answer, metadata) is None
