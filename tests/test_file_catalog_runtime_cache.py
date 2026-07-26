from unittest.mock import MagicMock, patch

from app import config, file_catalog
from app.rbac import Principal


def _published_entry():
    return {
        "file_id": "f1",
        "collection": "public_fees",
        "status": "published",
        "classification": "university_public",
        "allowed_roles": ["guest", "student", "employee", "admin"],
        "owner_id": None,
        "published_version": 2,
        "updated_at": "2026-07-25T00:00:00+00:00",
    }


def _published_version():
    return {
        "file_id": "f1",
        "version": 2,
        "conflict_resolutions": {
            "c1": {
                "fact_key": "fees:application",
                "selected_value": "20",
                "selected_source": "public_fees",
            }
        },
    }


def test_governance_refresh_uses_one_catalog_and_one_bulk_version_query(
    tmp_path,
):
    catalog = MagicMock()
    versions = MagicMock()
    catalog.find.return_value = [_published_entry()]
    versions.find.return_value = [_published_version()]
    file_catalog._reset_runtime_governance_cache_for_tests()

    with patch.object(config, "API_ENV", "development"), \
         patch.object(
             config,
             "FILE_GOVERNANCE_SNAPSHOT_PATH",
             str(tmp_path / "governance.json"),
         ), \
         patch("app.file_catalog._catalog", return_value=catalog), \
         patch("app.file_catalog._versions", return_value=versions):
        refreshed = file_catalog.refresh_runtime_governance()
        cached = file_catalog.runtime_governance_snapshot(
            schedule_refresh=False
        )

    assert refreshed["diagnostics"]["status"] == "ready"
    assert cached["diagnostics"]["cache_hit"] is True
    assert cached["recency"]["public_fees"].startswith("2026-07-25")
    assert (
        cached["fact_resolutions"]["fees:application"]["selected_value"]
        == "20"
    )
    catalog.find.assert_called_once_with({})
    versions.find.assert_called_once()
    versions.find_one.assert_not_called()


def test_mongo_failure_is_visible_and_not_retried_on_each_lookup(tmp_path):
    catalog = MagicMock()
    catalog.find.side_effect = RuntimeError("DNS resolution timed out")
    file_catalog._reset_runtime_governance_cache_for_tests()

    with patch.object(config, "API_ENV", "development"), \
         patch.object(
             config,
             "FILE_GOVERNANCE_SNAPSHOT_PATH",
             str(tmp_path / "missing.json"),
         ), \
         patch("app.file_catalog._catalog", return_value=catalog):
        failed = file_catalog.refresh_runtime_governance()
        first = file_catalog.runtime_governance_snapshot()
        second = file_catalog.runtime_governance_snapshot()

    assert failed["diagnostics"]["status"] == "unavailable"
    assert failed["diagnostics"]["last_error"]["category"] == "dns"
    assert first["diagnostics"]["status"] == "unavailable"
    assert second["diagnostics"]["status"] == "unavailable"
    catalog.find.assert_called_once_with({})


def test_persisted_snapshot_keeps_public_answers_available_when_mongo_fails(
    tmp_path,
):
    snapshot_path = tmp_path / "governance.json"
    catalog = MagicMock()
    versions = MagicMock()
    catalog.find.return_value = [_published_entry()]
    versions.find.return_value = [_published_version()]
    file_catalog._reset_runtime_governance_cache_for_tests()

    with patch.object(config, "API_ENV", "development"), \
         patch.object(
             config,
             "FILE_GOVERNANCE_SNAPSHOT_PATH",
             str(snapshot_path),
         ), \
         patch("app.file_catalog._catalog", return_value=catalog), \
         patch("app.file_catalog._versions", return_value=versions):
        file_catalog.refresh_runtime_governance()

    file_catalog._reset_runtime_governance_cache_for_tests()
    unavailable_catalog = MagicMock()
    unavailable_catalog.find.side_effect = RuntimeError(
        "DNS resolution timed out"
    )
    with patch.object(config, "API_ENV", "development"), \
         patch.object(
             config,
             "FILE_GOVERNANCE_SNAPSHOT_PATH",
             str(snapshot_path),
         ), \
         patch("app.file_catalog._catalog", return_value=unavailable_catalog):
        loaded = file_catalog.load_persisted_runtime_governance()
        stale = file_catalog.refresh_runtime_governance()
        allowed = file_catalog.allowed_collections(
            Principal.guest("guest:test"),
            {"public_fees"},
        )

    assert loaded["diagnostics"]["status"] == "stale"
    assert stale["diagnostics"]["status"] == "stale"
    assert stale["diagnostics"]["last_error"]["category"] == "dns"
    assert allowed == {"public_fees"}
