import pytest

from celeris.objective_preflight import (audit_objective_inputs, correction_inventory,
    inspect_inputs, protected_inventory)
from celeris.storage import file_hash, write_json


def test_expanded_inventory_covers_every_saved_evidence_family(tmp_path):
    from celeris.objective_preflight import PROTECTED_DIRECTORIES
    for name in PROTECTED_DIRECTORIES:
        directory = tmp_path / name / "old"
        directory.mkdir(parents=True)
        (directory / "opaque.bin").write_bytes(b"never decode locked truth")
    (tmp_path / "active_run.json").write_text("pointer")
    baseline = protected_inventory(tmp_path)
    assert len(baseline) == len(PROTECTED_DIRECTORIES) + 1
    assert "scenarios/old/opaque.bin" in baseline
    (tmp_path / "challengers" / "old" / "opaque.bin").write_bytes(b"changed")
    after = protected_inventory(tmp_path)
    assert after != baseline
    assert sum(after[key] != value for key, value in baseline.items()) == 1


def test_wrong_source_pin_rejected_before_reading_any_payload(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("{}")
    def forbidden(*args):
        raise AssertionError("Payloads must not be read after manifest mismatch")
    monkeypatch.setattr("celeris.objective_preflight.verify_challengers", forbidden)
    with pytest.raises(ValueError, match="explicit pin"):
        inspect_inputs(tmp_path, "0" * 64)


def test_existing_receipt_and_protected_destination_rejected_before_audit(tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("No reads or writes allowed after destination rejection")
    monkeypatch.setattr("celeris.objective_preflight.protected_inventory", forbidden)
    destination = tmp_path / "objective_audits" / "existing.json"
    destination.parent.mkdir()
    destination.write_text("old")
    with pytest.raises(FileExistsError, match="immutable"):
        audit_objective_inputs(tmp_path, destination)
    assert destination.read_text() == "old"
    with pytest.raises(ValueError, match="objective_audits"):
        audit_objective_inputs(tmp_path, tmp_path / "active_run.json")
    with pytest.raises(ValueError, match="bundle ID"):
        audit_objective_inputs(tmp_path, destination.parent / "new.json", bundle_id="../runs")


def test_b1_residuals_cannot_enable_c25_correction(tmp_path):
    path = tmp_path / "residual_banks" / "source_run" / "bank"
    path.mkdir(parents=True)
    write_json(path / "protocol.json", {"model_id": "B1"})
    write_json(path / "manifest.json", {"run_id": "bank", "artifacts": [{"artifact_kind": "protocol",
        "relative_path": "protocol.json", "sha256": file_hash(path / "protocol.json")}]})
    before = protected_inventory(tmp_path)
    audit = correction_inventory(tmp_path)
    assert audit["status"] == "skipped_insufficient_prior_c25_oof_support"
    assert not audit["correction_enabled"] and not audit["new_bank_fitting_allowed"]
    assert audit["banks"][0]["model"] == "B1"
    assert protected_inventory(tmp_path) == before
    write_json(path / "protocol.json", {"model_id": "C_25"})
    with pytest.raises(ValueError, match="integrity"):
        correction_inventory(tmp_path)


@pytest.mark.parametrize("model", [None, "C_25", "A_ALL"])
def test_unknown_or_claimed_c25_lineage_requires_independent_review(tmp_path, model):
    path = tmp_path / "residual_banks" / "unreviewed"
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"model_id": model})
    audit = correction_inventory(tmp_path)
    assert audit["status"] == "requires_prior_lineage_review"
    assert not audit["correction_enabled"]


def test_residual_metadata_path_escape_rejected(tmp_path):
    path = tmp_path / "residual_banks" / "bank"
    path.mkdir(parents=True)
    write_json(path / "manifest.json", {"artifacts": [{"artifact_kind": "protocol",
        "relative_path": "../../outside.json", "sha256": "0" * 64}]})
    with pytest.raises(ValueError, match="integrity"):
        correction_inventory(tmp_path)
