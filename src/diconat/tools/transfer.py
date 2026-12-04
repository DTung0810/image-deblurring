"""Export and verify an immutable stopped-run bundle."""

import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from diconat.engine.run_store import RunStore
from diconat.io import (
    atomic_bytes,
    file_hash,
    publication_lock,
    read_json,
    sync_directory,
    unique_id,
    within,
    write_json,
)


def _transfer_paths(store, checkpoint, lineage):
    run = store.path
    yield from (
        run / name
        for name in ("run.json", "config.resolved.yaml", "assumptions.snapshot.json")
    )
    ids = {checkpoint["checkpoint_id"]}
    for entry in ("best", "pending_checkpoint"):
        if checkpoint[entry]:
            ids.add(checkpoint[entry]["checkpoint_id"])
    for identity in sorted(ids):
        directory, _ = store.select(identity)
        yield from sorted(directory.iterdir())
    for relative in ("provenance", "manifests", "pointers"):
        yield from sorted(
            path
            for path in (run / relative).rglob("*")
            if path.is_file() and path != run / "provenance/transfer_import.json"
        )
    yield store.ledger
    included = set()
    for node in lineage:
        for span in node["spans"]:
            included.add(within(run, span["path"]))
    for file in sorted((run / "attempts").glob("*/*")):
        if file.is_file() and (
            file.name not in {"train_steps.jsonl", "epoch_events.jsonl"}
            or file in included
        ):
            yield file
    evaluation_dirs = {item["path"] for item in checkpoint["evaluations"]}
    hide = checkpoint.get("hide_evaluation")
    if hide and hide.get("path"):
        evaluation_dirs.add(hide["path"])
    for relative in sorted(evaluation_dirs):
        directory = within(run, relative)
        for name in ("evaluation.json", "summary.json", "per_image.csv"):
            yield directory / name


def _validate_payload(store):
    _, checkpoint = store.select("latest")
    lineage = store.lineage(checkpoint["checkpoint_id"])
    for kind in ("train_steps", "epoch_events"):
        for _ in store.records(lineage, kind):
            pass
    for entry in ("best", "pending_checkpoint"):
        if checkpoint[entry]:
            store.select(checkpoint[entry]["checkpoint_id"])
    if checkpoint["best"] and store.pointer("best_gopro") != checkpoint["best"]:
        raise ValueError("Best pointer does not match committed state")
    if not checkpoint["best"] and (store.path / "pointers/best_gopro.json").exists():
        raise ValueError("Run has a stale best pointer")
    evaluations = [*checkpoint["evaluations"]]
    hide = checkpoint["hide_evaluation"]
    if hide and hide.get("path"):
        evaluations.append(hide)
    for item in evaluations:
        directory = within(store.path, item["path"])
        for filename, digest_name in (
            ("summary.json", "summary_sha256"),
            ("evaluation.json", "evaluation_sha256"),
        ):
            if file_hash(directory / filename) != item[digest_name]:
                raise ValueError(f"Evaluation checksum mismatch: {directory}")
        if (
            file_hash(directory / "per_image.csv")
            != read_json(directory / "evaluation.json")["per_image_sha256"]
        ):
            raise ValueError(f"Per-image checksum mismatch: {directory}")
    return checkpoint, lineage


def export_run(run):
    store = RunStore(run)
    with store.writer():
        meta = store.get_run()
        if meta["status"] not in ("STOPPED", "FINISHED"):
            raise ValueError(
                "Stop the source run and verify its checkpoint before transfer"
            )
        checkpoint, lineage = _validate_payload(store)
        root = (
            store.path.parents[2] if meta["mode"] == "formal" else store.path.parents[1]
        )
        parent = root / "transfers/outgoing"
        parent.mkdir(parents=True, exist_ok=True)
        identity = unique_id()
        temporary = parent / f".staging_{identity}"
        temporary.mkdir()
        try:
            payload = sorted(set(_transfer_paths(store, checkpoint, lineage)))
            inventory = {
                p.relative_to(store.path).as_posix(): file_hash(p) for p in payload
            }
            manifest = {
                "schema": "diconat_transfer_v1",
                "run_id": meta["run_id"],
                "source": str(store.path),
                "scientific_hash": meta["scientific_hash"],
                "checkpoint_id": checkpoint["checkpoint_id"],
                "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
                "files": inventory,
            }
            write_json(temporary / "transfer_manifest.json", manifest)
            bundle = temporary / "run_bundle.tar"
            with tarfile.open(bundle, "w", dereference=True) as tar:
                tar.add(
                    temporary / "transfer_manifest.json",
                    arcname="transfer_manifest.json",
                    recursive=False,
                )
                for path in payload:
                    tar.add(
                        path,
                        arcname="run/" + path.relative_to(store.path).as_posix(),
                        recursive=False,
                    )
            with bundle.open("r+b") as stream:
                os.fsync(stream.fileno())
            atomic_bytes(
                temporary / "SHA256SUMS",
                (
                    f"{file_hash(bundle)}  run_bundle.tar\n"
                    f"{file_hash(temporary / 'transfer_manifest.json')}  transfer_manifest.json\n"
                ).encode("ascii"),
            )
            target = parent / identity
            os.rename(temporary, target)
            sync_directory(parent)
            return target / "run_bundle.tar"
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


def import_run(bundle, machine):
    from diconat.config import EXPERIMENTS, MODES
    from diconat.reporting.curves import plot_run

    bundle = Path(bundle).resolve()
    checksum_file = bundle.parent / "SHA256SUMS"
    hashes = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in checksum_file.read_text(encoding="utf-8").splitlines()
    }
    if hashes.get(bundle.name) != file_hash(bundle):
        raise ValueError("Transfer bundle checksum mismatch")
    root = Path(machine["paths"]["output_root"])
    staging = root / "transfers/incoming" / f".staging_{unique_id()}"
    staging.mkdir(parents=True)
    try:
        with tarfile.open(bundle, "r:") as tar:
            extracted = set()
            for member in tar:
                candidate = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or candidate.as_posix() != member.name
                    or candidate.is_absolute()
                    or ".." in candidate.parts
                    or "\\" in member.name
                    or member.name in extracted
                    or not (
                        member.name == "transfer_manifest.json"
                        or candidate.parts[0] == "run"
                    )
                ):
                    raise ValueError(
                        f"Unsafe or duplicate archive member: {member.name}"
                    )
                target = within(staging, member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    tar.extractfile(member) as source,
                    target.open("xb") as destination,
                ):
                    shutil.copyfileobj(source, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
                extracted.add(member.name)
        manifest_file = staging / "transfer_manifest.json"
        if hashes.get("transfer_manifest.json") != file_hash(manifest_file):
            raise ValueError("Transfer manifest checksum mismatch")
        manifest = read_json(manifest_file)
        run = staging / "run"
        if manifest["schema"] != "diconat_transfer_v1" or extracted - {
            "transfer_manifest.json"
        } != {"run/" + filename for filename in manifest["files"]}:
            raise ValueError("Transfer payload file set mismatch")
        for filename, checksum in manifest["files"].items():
            if file_hash(within(run, filename)) != checksum:
                raise ValueError(f"Transfer checksum mismatch: {filename}")
        store = RunStore(run)
        meta = store.get_run()
        checkpoint, _ = _validate_payload(store)
        run_id = meta["run_id"]
        if (
            run_id != manifest["run_id"]
            or "/" in run_id
            or "\\" in run_id
            or run_id in ("", ".", "..")
            or meta["mode"] not in MODES
            or meta["experiment"] not in EXPERIMENTS
            or meta["scientific_hash"] != manifest["scientific_hash"]
            or checkpoint["checkpoint_id"] != manifest["checkpoint_id"]
            or checkpoint["manifest_sha256"] != manifest["checkpoint_manifest_sha256"]
        ):
            raise ValueError("Transferred run identity mismatch")
        history = plot_run(run)
        if not history["history_complete"]:
            raise ValueError("Committed history incomplete after transfer")
        output_mode = root / meta["mode"]
        if meta["mode"] == "formal":
            output_mode /= meta["experiment"]
        output_mode.mkdir(parents=True, exist_ok=True)
        destination = output_mode / run_id
        transfer_record = {
            "manifest": manifest,
            "destination": str(destination),
            "machine": machine["machine_id"],
            "source_approval_preserved": True,
        }
        write_json(
            run / "provenance/migrations" / f"{unique_id()}.json", transfer_record
        )
        write_json(run / "provenance/transfer_import.json", transfer_record)
        with publication_lock(output_mode / ".transfer_import.lock"):
            if destination.exists():
                raise FileExistsError(f"Destination already exists: {destination}")
            os.rename(run, destination)
            sync_directory(output_mode)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)
