import shutil
from pathlib import Path

import pytest
import yaml

from diconat.config import (
    ConfigError,
    resolve_machine,
    resolve_recipe,
    scientific_identity,
)
from diconat.io import file_hash, read_json

from test_reporting_history import history_fixture


def test_machine_config_cannot_change_science(tmp_path):
    original = resolve_recipe("baseline", "formal")
    config = tmp_path / "machine.yaml"
    template = yaml.safe_load(
        Path("configs/machines/ubuntu_server.example.yaml").read_text()
    )
    template["paths"]["gopro_root"] = str(tmp_path / "different-dataset-root")
    template["loader"]["num_workers"] = 0
    config.write_text(yaml.safe_dump(template))
    machine = resolve_machine(config)
    assert not machine["loader"]["persistent_workers"]
    assert "prefetch_factor" not in machine["loader"]
    assert scientific_identity(
        original, {"gopro_train": "hash"}
    ) == scientific_identity(
        resolve_recipe("baseline", "formal"), {"gopro_train": "hash"}
    )
    template["training"] = {"batch": 2}
    config.write_text(yaml.safe_dump(template))
    with pytest.raises(ConfigError, match="Unknown field"):
        resolve_machine(config)


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="Linux writer locks")
def test_transfer_verified_roundtrip(tmp_path):
    from diconat.engine.run_store import RunStore
    from diconat.tools.transfer import export_run, import_run

    store, history, state = history_fixture(tmp_path / "origin" / "smoke")
    with store.writer():
        store.commit(state, history, "fixture_attempt", 3)
    bundle = export_run(store.path)
    machine = {
        "machine_id": "destination",
        "paths": {"output_root": str(tmp_path / "destination")},
    }
    result = import_run(bundle, machine)
    assert RunStore(result).pointer("latest") == store.pointer("latest")
    assert (result / "reports/curves/history_manifest.json").is_file()
    corrupted = tmp_path / "corrupt"
    corrupted.mkdir()
    shutil.copyfile(bundle, corrupted / bundle.name)
    shutil.copyfile(bundle.parent / "SHA256SUMS", corrupted / "SHA256SUMS")
    with (corrupted / bundle.name).open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        import_run(corrupted / bundle.name, machine)


@pytest.mark.gpu
def test_cross_host_migration(target, evidence, request, tmp_path):
    from diconat.engine.run_store import RunStore
    from diconat.io import digest
    from diconat.reporting.curves import reconstruct

    directory = request.config.getoption("--migration-run")
    if directory is None:
        pytest.skip(
            "Provide a run imported and resumed on this target with --migration-run"
        )
    store = RunStore(directory)
    transfer = read_json(store.path / "provenance/transfer_import.json")["manifest"]
    details = store.get_run()
    original_id = transfer["checkpoint_id"]
    _, latest = store.select("latest")
    lineage = store.lineage(latest["checkpoint_id"])
    origin = next(node for node in lineage if node["checkpoint_id"] == original_id)
    assert origin["manifest_sha256"] == transfer["checkpoint_manifest_sha256"]
    assert (
        latest["global_step"] > origin["global_step"]
        and latest["scientific_hash"] == transfer["scientific_hash"]
    )
    before = read_json(
        store.path / "attempts" / origin["attempt_id"] / "environment.json"
    )
    after = read_json(
        store.path / "attempts" / details["latest_attempt"] / "environment.json"
    )
    assert (
        before["execution_fingerprint"]
        != after["execution_fingerprint"]
        == digest(target[2])
    )
    assert (
        read_json(store.path / "attempts" / details["latest_attempt"] / "attempt.json")[
            "compatibility"
        ]
        == "migrated"
    )
    for name, expected in transfer["files"].items():
        if name.startswith(("manifests/", "provenance/")):
            assert file_hash(store.path / name) == expected
    history, rows, evaluations = reconstruct(store.path)
    assert history["history_complete"] and rows
    from test_data_resume import test_order_crop_and_worker_resume

    test_order_crop_and_worker_resume(tmp_path)
    assert (store.path / "reports/curves/training_curve.svg").is_file()
    evidence(
        target,
        "G7",
        {"cross_host", "bundle", "resume", "worker_counts", "plots", "history_parity"},
        details={
            "run_id": details["run_id"],
            "source_fingerprint": before["execution_fingerprint"],
            "destination_fingerprint": after["execution_fingerprint"],
            "epochs": len(rows),
            "scheduled_evaluations": len(evaluations),
        },
    )


@pytest.mark.gpu
def test_formal_preflight(target, evidence, request, tmp_path):
    from diconat.data.manifest import DEFAULT_ROOT, read_manifest
    from diconat.provenance import require_approval
    from diconat.reporting.curves import reconstruct
    from diconat.tools.inspect_model import inspect_model

    from test_protocol_boundaries import (
        test_final_epoch_phases_and_strict_cursor,
        test_formal_completion_requires_all_scheduled_results_and_valid_hide,
    )

    run = request.config.getoption("--pilot-run")
    if run is None:
        pytest.skip("Provide a completed real baseline pilot with --pilot-run")
    info, epochs, evaluations = reconstruct(run)
    assert (
        info["mode"] == "pilot"
        and info["experiment"] == "baseline"
        and info["history_complete"]
    )
    assert (
        len(epochs) == 2
        and len(evaluations) == 2
        and all(row["benchmark_valid"] for row in evaluations)
    )
    from diconat.io import digest

    pilot = read_json(Path(run) / "run.json")
    environment = read_json(
        Path(run) / "attempts" / pilot["latest_attempt"] / "environment.json"
    )
    assert environment["execution_fingerprint"] == digest(target[2])
    assert pilot["protocol_complete"]
    manifests = {
        name: read_manifest(DEFAULT_ROOT, name)[1]
        for name in ("gopro_train", "gopro_test", "hide_test")
    }
    audit = read_json(DEFAULT_ROOT / "audit_report.json")
    assert all(record["status"] == "PASS" for record in audit["datasets"].values())
    model_audit = inspect_model("baseline", tmp_path / "architecture_validation.json")
    assert len(read_json(model_audit)["variants"]) == 6
    test_final_epoch_phases_and_strict_cursor()
    test_formal_completion_requires_all_scheduled_results_and_valid_hide()
    from test_reporting_history import test_weighted_history_and_rollback

    test_weighted_history_and_rollback(tmp_path / "rollback")
    machine, _, execution = target
    with pytest.raises(FileNotFoundError):
        require_approval(
            machine | {"machine_id": "_fixture_no_approval"},
            execution,
            "fixture",
            manifests,
        )
    evidence(
        target,
        "preflight_reports",
        {
            "data",
            "model",
            "metrics",
            "history",
            "completion",
            "pilot",
            "approval_rejection",
        },
        details={"manifest_hashes": manifests, "pilot_run": str(run)},
        coverage={"real_pilot": True},
    )
