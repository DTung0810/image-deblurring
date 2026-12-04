"""Execution checks and evidence-based formal approval."""

import subprocess
import tempfile
import time
from pathlib import Path

from diconat.config import EXPERIMENTS, resolve_recipe, scientific_identity
from diconat.data.manifest import DEFAULT_ROOT, read_manifest
from diconat.io import digest, file_hash, read_json, unique_id, utc_now, write_json
from diconat.provenance import (
    APPROVAL_SCHEMA,
    GATES,
    approval_path,
    collect,
    configure_torch,
    file_evidence,
    verify_stack,
)

REQUIRED_CHECKS = {
    "G0": {"lock", "dependencies", "cuda_tensor", "imports", "flags", "storage"},
    "G1": {"forward", "gradients", "deterministic_repeat", "boundaries", "small_map"},
    "G2": {"batch4", "batch3", "optimizer", "finite", "parameter_count", "sharing"},
    "G3": {"native_gopro", "native_hide", "all_shapes", "five_metrics", "batch1"},
    "G4": {
        "warmup",
        "timed_updates",
        "native_repeats",
        "checkpoint_io",
        "evaluation",
        "memory",
    },
    "G5": {
        "full_epoch",
        "mid_epoch",
        "batch_last",
        "finalize_pending",
        "eval_pending",
        "lr_boundary",
        "state_equality",
    },
    "G6": {
        "staging_fault",
        "publication_fault",
        "best_repair",
        "checksum_recovery",
        "rollback_history",
    },
    "G7": {
        "cross_host",
        "bundle",
        "resume",
        "worker_counts",
        "plots",
        "history_parity",
    },
}


def report(
    machine, gate, execution, checks, *, details=None, coverage=None, command=None
):
    if any(value not in ("PASS", "FAIL", "NOT_RUN") for value in checks.values()):
        raise ValueError("Invalid evidence status")
    status = (
        "FAIL"
        if "FAIL" in checks.values()
        else "NOT_RUN"
        if not checks or "NOT_RUN" in checks.values()
        else "PASS"
    )
    destination = Path(machine["paths"]["output_root"]) / (
        "benchmarks" if gate in ("G2", "G3", "G4") else "checks"
    )
    path = destination / f"{gate}_{unique_id()}.json"
    write_json(
        path,
        {
            "schema": "diconat_gate_report_v1",
            "gate_id": gate,
            "status": status,
            "created_at_utc": utc_now(),
            "host_id": machine["machine_id"],
            "execution_fingerprint": digest(execution)
            if execution is not None
            else None,
            "execution_metadata": execution,
            "checks": checks,
            "details": details or {},
            "coverage": coverage or {},
            "command": command,
        },
    )
    return path


def storage_probe(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        path = Path(scratch) / "probe.json"
        write_json(path, {"probe": "diconat"})
        if read_json(path) != {"probe": "diconat"}:
            raise OSError("Atomic storage probe failed")
    return {"device": root.stat().st_dev, "probe_seconds": time.monotonic() - started}


def doctor(machine):
    checks, details = {}, {}
    execution = None
    try:
        import numpy
        import piq
        import torch
        import torchvision

        details["imports"] = {
            module.__name__: module.__version__
            for module in (numpy, piq, torch, torchvision)
        }
        checks["imports"] = "PASS"
        device = configure_torch(machine)
        execution = collect(device)
        verify_stack(execution)
        checks["flags"] = "PASS"
        for key, command in (
            ("lock", ["uv", "lock", "--check"]),
            ("dependencies", ["uv", "pip", "check"]),
        ):
            command_result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            checks[key] = "PASS" if command_result.returncode == 0 else "FAIL"
            details[key] = (command_result.stdout + command_result.stderr).strip()
        tensor = torch.ones(1, device=device, dtype=torch.float32)
        checks["cuda_tensor"] = "PASS" if tensor.sum().item() == 1.0 else "FAIL"
        details["storage"] = storage_probe(machine["paths"]["output_root"])
        checks["storage"] = "PASS"
        try:
            index = read_json(DEFAULT_ROOT / "manifest_index.json")
            details["manifest_hashes"] = {
                name: read_manifest(DEFAULT_ROOT, name)[1]
                for name in index["manifests"]
            }
        except (OSError, ValueError, KeyError) as error:
            details["manifest_status"] = str(error)
    except (
        OSError,
        ValueError,
        ImportError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        details["error"] = str(error)
        checks["setup"] = "FAIL"
    for check in REQUIRED_CHECKS["G0"]:
        checks.setdefault(check, "NOT_RUN")
    path = report(
        machine, "G0", execution, checks, details=details, command="diconat doctor"
    )
    return path, all(value == "PASS" for value in checks.values())


def approve(machine, gate_index):
    device = configure_torch(machine)
    execution = collect(device, formal=True)
    fingerprint = digest(execution)
    root = Path(machine["paths"]["output_root"])
    index = read_json(gate_index)
    needed = {*GATES[:-1], "metric_reports", "preflight_reports"}
    if not isinstance(index, dict) or set(index) != needed:
        raise ValueError(
            "Gate index requires G0–G7, metric_reports and preflight_reports"
        )
    hashes = {
        name: read_manifest(DEFAULT_ROOT, name)[1]
        for name in ("gopro_train", "gopro_test", "hide_test")
    }
    scientific = {
        experiment: scientific_identity(
            resolve_recipe(experiment, "formal"),
            hashes
            if experiment == "baseline"
            else {k: v for k, v in hashes.items() if k != "hide_test"},
        )
        for experiment in EXPERIMENTS
    }
    approval_gates = {}
    pilot_evidence = False
    save_p95_values = []
    for gate in sorted(needed):
        entries = index[gate]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Missing indexed evidence for {gate}")
        coverage, experiments = set(), set()
        for entry in entries:
            evidence = file_evidence(root, entry)
            if (
                evidence.get("schema") != "diconat_gate_report_v1"
                or evidence.get("status") != "PASS"
                or evidence.get("execution_fingerprint") != fingerprint
                or evidence.get("gate_id") != gate
                or evidence.get("host_id") != machine["machine_id"]
            ):
                raise ValueError(f"Wrong or failing evidence: {entry['report_path']}")
            if gate == "G0" and evidence["details"].get("manifest_hashes") != hashes:
                raise ValueError("G0 data evidence differs from the current manifests")
            coverage.update(
                key for key, value in evidence["checks"].items() if value == "PASS"
            )
            experiments.update(evidence["coverage"].get("experiments", []))
            if gate in {"G2", "G3", "G4"}:
                for experiment in evidence["coverage"].get("experiments", []):
                    if (
                        evidence["coverage"]["scientific_hashes"][experiment]
                        != scientific[experiment]
                    ):
                        raise ValueError(
                            f"Benchmark evidence is for different data or recipe: {experiment}"
                        )
            if gate == "G4":
                save_p95_values.append(
                    evidence["details"]["checkpoint_save_p95_seconds"]
                )
            if gate == "preflight_reports":
                pilot_evidence |= evidence["coverage"].get("real_pilot") is True
        required = REQUIRED_CHECKS.get(
            gate,
            {
                "metric_reports": {"psnr_mse", "ssim3d", "ms_ssim", "vif"},
                "preflight_reports": {
                    "data",
                    "model",
                    "metrics",
                    "history",
                    "completion",
                    "pilot",
                    "approval_rejection",
                },
            }.get(gate, set()),
        )
        if not required <= coverage:
            raise ValueError(f"{gate}: missing checks {sorted(required - coverage)}")
        if gate in {"G2", "G3", "G4"} and experiments != set(EXPERIMENTS):
            raise ValueError(f"{gate}: all six experiments must be represented")
        if gate in GATES:
            path = report(
                machine,
                gate,
                execution,
                {key: "PASS" for key in coverage},
                coverage={"experiments": sorted(experiments)},
                command="diconat doctor --approve",
            )
            write_json(path, read_json(path) | {"inputs": entries})
            approval_gates[gate] = {
                "status": "PASS",
                "report_path": path.relative_to(root).as_posix(),
                "report_sha256": file_hash(path),
            }
    storage = storage_probe(root)
    if (
        not pilot_evidence
        or not save_p95_values
        or machine["session"]["stop_grace_seconds"] <= max(save_p95_values)
    ):
        raise ValueError(
            "Formal approval requires a real pilot and stop grace above checkpoint p95"
        )
    g8 = report(
        machine,
        "G8",
        execution,
        {
            "evidence": "PASS",
            "storage": "PASS",
            "checkpoint_grace": "PASS",
            "real_pilot": "PASS",
        },
        details={
            "storage": storage,
            "checkpoint_save_p95_seconds": max(save_p95_values),
        },
        command="diconat doctor --approve",
    )
    write_json(
        g8,
        read_json(g8)
        | {"inputs": index["metric_reports"] + index["preflight_reports"]},
    )
    approval_gates["G8"] = {
        "status": "PASS",
        "report_path": g8.relative_to(root).as_posix(),
        "report_sha256": file_hash(g8),
    }
    path = approval_path(machine["machine_id"], fingerprint)
    write_json(
        path,
        {
            "schema": APPROVAL_SCHEMA,
            "host_id": machine["machine_id"],
            "execution_fingerprint": fingerprint,
            "execution_metadata": execution,
            "status": "PASS",
            "gates": approval_gates,
            "coverage": {
                "scientific_hashes": sorted(scientific.values()),
                "manifest_hashes": hashes,
                "backend": execution["attention"]["version"],
                "storage_device": storage["device"],
            },
            "created_at_utc": utc_now(),
        },
    )
    from diconat.io import write_csv

    matrix = Path("environment/compatibility_matrix.csv")
    import csv

    rows = []
    if matrix.exists():
        with matrix.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["fingerprint"] != fingerprint]
    rows.append(
        {
            "fingerprint": fingerprint,
            "host_id": machine["machine_id"],
            "gpu": execution["gpu"]["name"],
            "os": execution["os"]["kind"],
            "dependency_import": "PASS",
            "attention_forward_gradient": "PASS",
            "metrics": "PASS",
            "reporting": "PASS",
            "strict_resume": "PASS",
            "approval": str(path),
        }
    )
    write_csv(matrix, rows)
    return path
