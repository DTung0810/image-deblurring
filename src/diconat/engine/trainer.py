"""Paper training protocol with transactional resume at optimizer-update boundaries."""

import hashlib
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from diconat.config import resolve_recipe, scientific_identity
from diconat.data.dataset import PairedDataset
from diconat.data.manifest import DEFAULT_ROOT, read_manifest, split_root, verify_images
from diconat.data.sampler import EpochBatchSampler
from diconat.engine.checkpoint import capture_rng, cpu_snapshot, read_state, restore_rng
from diconat.engine.control import StopController
from diconat.engine.history import History
from diconat.engine.run_store import RunStore
from diconat.engine.state import (
    EPOCH_FINALIZE_PENDING,
    EVAL_PENDING,
    FINISHED,
    TRAIN,
    TRAINING_COMPLETE,
    new_epoch,
    protocol_failures,
    validate_state,
)
from diconat.evaluation.metrics import decode_score
from diconat.evaluation.runner import evaluate
from diconat.io import (
    atomic_bytes,
    digest,
    file_hash,
    publication_lock,
    read_json,
    unique_id,
    utc_now,
    write_json,
)
from diconat.losses.restoration import restoration_loss
from diconat.models.network import build_model
from diconat.provenance import code_identity, collect, configure_torch, require_approval


@dataclass
class DataInputs:
    records: dict
    roots: dict
    hashes: dict


def data_inputs(machine, recipe, directory=DEFAULT_ROOT, *, verify=True):
    directory = Path(directory)
    records, roots, hashes = {}, {}, {}
    names = (
        ("gopro_train", "gopro_test", "hide_test")
        if recipe["experiment"] == "baseline"
        else (
            "gopro_train",
            "gopro_test",
        )
    )
    audit_path = directory / "audit_report.json"
    audits = read_json(audit_path)["datasets"] if audit_path.exists() else None
    for name in names:
        entries, hashes[name] = read_manifest(directory, name)
        roots[name] = split_root(machine, name)
        if audits is not None:
            audit = audits[name.split("_")[0]]
            if (
                audit["status"] != "PASS"
                or audit["manifest_hashes"][name] != hashes[name]
            ):
                raise ValueError(f"Data audit missing or inconsistent for {name}")
        elif directory == DEFAULT_ROOT:
            raise ValueError("Run prepare-data before training")
        if verify:
            verify_images(roots[name], entries)
        limit = {
            "gopro_train": recipe["budget"]["train_limit"],
            "gopro_test": recipe["budget"]["gopro_limit"],
        }.get(name)
        records[name] = entries[:limit]
    return DataInputs(records, roots, hashes)


def build_optimizer(model, recipe):
    train = recipe["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train["learning_rate"],
        betas=tuple(train["betas"]),
        eps=train["eps"],
        weight_decay=0,
        amsgrad=False,
        maximize=False,
        capturable=False,
        differentiable=False,
        foreach=False,
        fused=False,
        decoupled_weight_decay=False,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=train["lr_step_epochs"],
        gamma=train["lr_gamma"],
    )
    return optimizer, scheduler


def _yaml(path, data):
    atomic_bytes(
        path, yaml.safe_dump(data, sort_keys=True, allow_unicode=True).encode("utf-8")
    )


def _model_hash(model):
    fingerprint = hashlib.sha256()
    for name, parameter in model.named_parameters():
        fingerprint.update(name.encode("utf-8") + b"\0")
        fingerprint.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def _write_provenance(store, recipe, execution, approval, data, initial_hash, model):
    run = store.path
    config_hash = scientific_identity(recipe, data.hashes)
    provenance = run / "provenance"
    provenance.mkdir()
    _yaml(run / "config.resolved.yaml", recipe)
    write_json(run / "assumptions.snapshot.json", recipe["assumptions"])
    code, patch = code_identity()
    write_json(provenance / "code.json", code)
    if patch and recipe["mode"] != "formal":
        atomic_bytes(provenance / "code.patch", patch)
    for filename in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copyfile(filename, provenance / filename)
    shutil.copyfile(
        "environment/backend_decision.md", provenance / "backend_decision.md"
    )
    if approval is not None:
        atomic_bytes(provenance / "environment_approval.json", approval.read_bytes())
    snapshot = run / "manifests"
    snapshot.mkdir()
    with publication_lock(DEFAULT_ROOT / ".publish.lock"):
        names = (
            "manifest_index.json",
            "audit_report.json",
            *(f"{name}.jsonl" for name in data.hashes),
        )
        for filename in names:
            atomic_bytes(snapshot / filename, (DEFAULT_ROOT / filename).read_bytes())
    for name, expected in data.hashes.items():
        _, actual = read_manifest(snapshot, name)
        if actual != expected:
            raise ValueError(f"Manifest changed during preflight: {name}")
    write_json(
        run / "run.json",
        {
            "schema": "diconat_run_v1",
            "run_id": run.name,
            "experiment": recipe["experiment"],
            "mode": recipe["mode"],
            "seed": recipe["training"]["seed"],
            "status": "STOPPED",
            "training_complete": False,
            "protocol_complete": False,
            "protocol_failure_reasons": [],
            "scientific_hash": config_hash,
            "config_sha256": file_hash(run / "config.resolved.yaml"),
            "provenance_digest": digest(
                {"code": code, "execution": execution, "data": data.hashes}
            ),
            "manifest_hashes": data.hashes,
            "latest_attempt": None,
            "created_at_utc": utc_now(),
            "initial_weights_sha256": initial_hash,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "parameter_order": [name for name, _ in model.named_parameters()],
            "parent": None,
        },
    )


def _open_attempt(store, attempt, machine, execution, approval, compatibility, source):
    directory = store.path / "attempts" / attempt
    directory.mkdir(parents=True, exist_ok=True)
    approval_hash = None
    if approval is not None:
        snapshot = directory / "environment_approval.json"
        atomic_bytes(snapshot, approval.read_bytes())
        approval_hash = file_hash(snapshot)
    _yaml(directory / "machine.resolved.yaml", machine)
    write_json(
        directory / "environment.json",
        execution
        | {
            "execution_fingerprint": digest(execution),
            "environment_approval_sha256": approval_hash,
        },
    )
    write_json(
        directory / "attempt.json",
        {
            "attempt_id": attempt,
            "machine_id": machine["machine_id"],
            "started_at_utc": utc_now(),
            "end_at_utc": None,
            "compatibility": compatibility,
            "resume_source": source,
        },
    )
    store.set_run(status="RUNNING", latest_attempt=attempt)
    return directory


def _close_attempt(store, directory, status, reason, elapsed):
    path = directory / "attempt.json"
    write_json(
        path,
        read_json(path)
        | {
            "end_at_utc": utc_now(),
            "status": status,
            "stop_reason": reason,
            "gpu_allocated_seconds_measured": elapsed,
        },
    )
    with (directory / "console.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{utc_now()} {status} {reason or ''}\n")
    store.set_run(status=status)


class Trainer:
    def __init__(
        self,
        store,
        recipe,
        machine,
        execution,
        data,
        device,
        model,
        history,
        stop,
        state=None,
    ):
        self.store = store
        self.recipe = recipe
        self.machine = machine
        self.fingerprint = digest(execution)
        self.data = data
        self.device = device
        self.model = model.to(device).train()
        self.optimizer, self.scheduler = build_optimizer(self.model, recipe)
        self.history = history
        self.stop = stop
        self.attempt = history.attempt.name
        self.worker_rng = torch.Generator()
        self.train = recipe["training"]
        self.budget = recipe["budget"]
        self.seed = self.train["seed"]
        self.count = len(data.records["gopro_train"])
        self.last_save = time.monotonic()
        self.last_step_saved = 0
        self.started = stop.started
        self.current_checkpoint = None
        self.pending_save_seconds = 0.0
        self.previous_gpu_seconds = 0.0
        if state is None:
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.random.default_generator.manual_seed(self.seed)
            torch.cuda.manual_seed(self.seed)
            self.worker_rng.manual_seed(self.seed)
            self.state = {
                "schema": "training_state_v1",
                "completed_epochs": 0,
                "global_step": 0,
                "checkpoint_sequence": 0,
                "evaluation_refs": [],
                "hide_evaluation": None,
                "pending_checkpoint": None,
                "best": None,
                "cumulative_train_seconds": 0.0,
                "gpu_allocated_seconds": 0.0,
                "gpu_allocation_lower_bound": False,
                "scientific_hash": scientific_identity(recipe, data.hashes),
                "manifest_hashes": data.hashes,
                "numpy_version": np.__version__,
                "base_seed": self.seed,
                "shuffle_rng": "diconat-shuffle-v1",
                "crop_rng": "diconat-crop-v1",
                "training_recipe": self.train,
                "evaluation_protocol": recipe["evaluation"],
            }
            new_epoch(self.state, self.count, self.seed, position=0)
        else:
            validate_state(state, recipe, self.count, data.hashes)
            self.state = state
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"], self.worker_rng)
            self.previous_gpu_seconds = state["gpu_allocated_seconds"]
            self.last_step_saved = state["global_step"]
            self.current_checkpoint = store.select("latest")[1]
            previous_attempt = (
                store.path
                / "attempts"
                / self.current_checkpoint["attempt_id"]
                / "attempt.json"
            )
            previous_elapsed = read_json(previous_attempt).get(
                "gpu_allocated_seconds_measured"
            )
            if previous_elapsed is not None:
                self.previous_gpu_seconds += max(
                    0.0, previous_elapsed - state["attempt_elapsed_seconds"]
                )
            else:
                state["gpu_allocation_lower_bound"] = True

    def allocation_seconds(self):
        return self.previous_gpu_seconds + (time.monotonic() - self.started)

    def commit(self):
        torch.cuda.synchronize(self.device)
        state = self.state
        state["attempt_elapsed_seconds"] = time.monotonic() - self.started
        state["gpu_allocated_seconds"] = (
            self.previous_gpu_seconds + state["attempt_elapsed_seconds"]
        )
        state["execution_fingerprint"] = self.fingerprint
        state["config_sha256"] = self.store.get_run()["config_sha256"]
        snapshot = state | {
            "model": cpu_snapshot(self.model.state_dict()),
            "optimizer": cpu_snapshot(self.optimizer.state_dict()),
            "scheduler": self.scheduler.state_dict(),
            "rng": capture_rng(self.worker_rng),
        }
        manifest, elapsed = self.store.commit(
            snapshot,
            self.history,
            self.attempt,
            self.machine["checkpoint"]["keep_recent"],
        )
        state["checkpoint_sequence"] = manifest["sequence"]
        state["history_frontier"] = snapshot["history_frontier"]
        self.current_checkpoint = manifest
        self.last_save = time.monotonic()
        self.last_step_saved = state["global_step"]
        self.pending_save_seconds += elapsed
        self.store.set_run(
            training_complete=state["completed_epochs"] == self.budget["epochs"]
        )
        return manifest

    def _autosave_due(self):
        policy = self.machine["checkpoint"]
        step_gap = self.state["global_step"] - self.last_step_saved
        return bool(
            (policy["every_n_updates"] and step_gap >= policy["every_n_updates"])
            or (
                policy["every_n_seconds"]
                and time.monotonic() - self.last_save >= policy["every_n_seconds"]
            )
        )

    def _batch(self, blur, sharp, ids, started):
        state = self.state
        train = self.train
        blur = blur.to(self.device, non_blocking=True)
        sharp = sharp.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        pixel, fft, weighted, total = restoration_loss(
            self.model(blur), sharp, train["lambda_fft"], train["fft_norm"]
        )
        if not torch.isfinite(total).item():
            raise FloatingPointError(f"Nonfinite training loss for {ids}")
        total.backward()
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        detached = torch.stack(
            (pixel, weighted, total) if fft is None else (pixel, weighted, total, fft)
        )
        pixel_value, weighted_value, total_value, *frequency = (
            detached.detach().cpu().tolist()
        )
        fft_value = frequency[0] if frequency else None
        elapsed = time.monotonic() - started
        batch_size = len(ids)
        state["global_step"] += 1
        state["next_sample_position"] += batch_size
        if state["next_sample_position"] == self.count:
            state["phase"] = EPOCH_FINALIZE_PENDING
        partial = state["partial_epoch"]
        partial["samples"] += batch_size
        partial["updates"] += 1
        partial["pixel_sum"] += pixel_value * batch_size
        partial["weighted_sum"] += weighted_value * batch_size
        partial["total_sum"] += total_value * batch_size
        if fft_value is not None:
            partial["fft_sum"] += fft_value * batch_size
        partial["train_seconds"] += elapsed
        partial["checkpoint_seconds"] += self.pending_save_seconds
        self.pending_save_seconds = 0.0
        state["cumulative_train_seconds"] += elapsed
        allocated = torch.cuda.max_memory_allocated(self.device)
        reserved = torch.cuda.max_memory_reserved(self.device)
        partial["peak_allocated_bytes"] = max(
            partial["peak_allocated_bytes"], allocated
        )
        partial["peak_reserved_bytes"] = max(partial["peak_reserved_bytes"], reserved)
        self.history.step(
            {
                "schema_version": 1,
                "run_id": self.store.path.name,
                "attempt_id": self.attempt,
                "epoch_index": state["epoch_index"],
                "global_step": state["global_step"],
                "next_sample_position": state["next_sample_position"],
                "batch_size_actual": batch_size,
                "pixel_loss": pixel_value,
                "fft_loss_raw": fft_value,
                "fft_loss_weighted": weighted_value,
                "total_loss": total_value,
                "lr": lr,
                "time_utc": utc_now(),
                "step_seconds": elapsed,
                "attempt_seconds": time.monotonic() - self.started,
                "sample_ids": list(ids),
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
            }
        )

    def _train_epoch(self):
        state = self.state
        epoch = state["epoch_index"]
        dataset = PairedDataset(
            self.data.roots["gopro_train"],
            self.data.records["gopro_train"],
            epoch=epoch,
            seed=self.seed,
        )
        sampler = EpochBatchSampler(
            state["permutation"].numpy(),
            state["next_sample_position"],
            self.train["batch_size"],
        )
        # Each recreated iterator consumes the same independent epoch seed.
        self.worker_rng.manual_seed(self.seed + epoch)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            generator=self.worker_rng,
            in_order=True,
            **self.machine["loader"],
        )
        torch.cuda.reset_peak_memory_stats(self.device)
        iterator = iter(loader)
        for _ in range(len(sampler)):
            if self.stop.requested():
                return
            started = time.monotonic()
            self._batch(*next(iterator), started)
            if self._autosave_due() or self.stop.requested():
                self.commit()
                if self.stop.requested():
                    return

    def _epoch_record(self, epoch, lr_used, evaluation_seconds=None):
        state, part = self.state, self.state["partial_epoch"]
        samples = part["samples"]
        duration = part["train_seconds"]
        return {
            "run_id": self.store.path.name,
            "experiment": self.recipe["experiment"],
            "seed": self.seed,
            "attempt_id": self.attempt,
            "epoch": epoch,
            "global_step_end": state["global_step"],
            "updates": part["updates"],
            "samples": samples,
            "pixel_loss_mean": part["pixel_sum"] / samples,
            "fft_loss_raw_mean": part["fft_sum"] / samples
            if self.train["lambda_fft"]
            else None,
            "fft_loss_weighted_mean": part["weighted_sum"] / samples,
            "total_loss_mean": part["total_sum"] / samples,
            "lr_used": lr_used,
            "lr_next": self.optimizer.param_groups[0]["lr"],
            "train_seconds": duration,
            "eval_seconds": evaluation_seconds,
            "checkpoint_seconds": part["checkpoint_seconds"],
            "cumulative_train_seconds": state["cumulative_train_seconds"],
            "cumulative_gpu_allocated_seconds_at_epoch": self.allocation_seconds(),
            "gpu_allocation_lower_bound": state["gpu_allocation_lower_bound"],
            "images_per_second": samples / duration if duration > 0 else None,
            "steps_per_second": part["updates"] / duration if duration > 0 else None,
            "peak_allocated_bytes": part["peak_allocated_bytes"],
            "peak_reserved_bytes": part["peak_reserved_bytes"],
        }

    def _finalize_epoch(self):
        state = self.state
        epoch = state["epoch_index"] + 1
        lr_used = self.optimizer.param_groups[0]["lr"]
        self.scheduler.step()
        state["completed_epochs"] = epoch
        state["epoch_record"] = self._epoch_record(epoch, lr_used)
        evaluation_due = epoch % self.budget["evaluation_every"] == 0
        refresh_curves = (
            not evaluation_due
            and epoch % self.machine["monitoring"]["curve_refresh_every_epochs"] == 0
        )
        if evaluation_due:
            state["phase"] = EVAL_PENDING
        else:
            self._publish_epoch()
        if evaluation_due or refresh_curves:
            self.commit()
        if self.recipe["mode"] == "formal" and epoch % 20 == 0:
            print(
                f"epoch {epoch}/{self.budget['epochs']} done",
                file=sys.stderr,
                flush=True,
            )
        if refresh_curves:
            self._plot()

    def _publish_epoch(self, evaluation_seconds=None):
        state = self.state
        record = state.pop("epoch_record")
        record["eval_seconds"] = evaluation_seconds
        self.history.epoch(record)
        if state["completed_epochs"] == self.budget["epochs"]:
            state["phase"] = TRAINING_COMPLETE
        else:
            new_epoch(state, self.count, self.seed, position=state["completed_epochs"])

    def _evaluation(self, name, checkpoint, purpose):
        dataset = name.split("_", 1)[0]
        return evaluate(
            self.model,
            self.data.roots[name],
            self.data.records[name],
            self.store.path,
            dataset,
            {
                key: checkpoint[key]
                for key in ("checkpoint_id", "manifest_sha256", "state_sha256")
            },
            self.recipe["evaluation"],
            self.data.hashes[name],
            self.device,
            purpose=purpose,
            execution_fingerprint=self.fingerprint,
            should_stop=self.stop.requested,
        )

    def _evaluate_gopro(self):
        state = self.state
        pending = state["pending_checkpoint"]
        if pending is None:
            pending = self.current_checkpoint
            state["pending_checkpoint"] = {
                key: pending[key]
                for key in ("checkpoint_id", "manifest_sha256", "state_sha256")
            }
        path, summary = self._evaluation("gopro_test", pending, "scheduled")
        epoch = state["completed_epochs"]
        self.store.event(
            self.attempt,
            {
                "partial": "EVAL_PARTIAL",
                "completed_valid": "EVAL_COMPLETE",
                "completed_invalid": "EVAL_COMPLETED_INVALID",
            }[summary["status"]],
            evaluation_id=summary["evaluation_id"],
            epoch=epoch,
        )
        if summary["status"] == "partial":
            return
        best = state["best"]
        score = summary["means"]["psnr"]
        if summary["benchmark_valid"] and (
            best is None or decode_score(score) >= decode_score(best["psnr"])
        ):
            best = {
                **state["pending_checkpoint"],
                "psnr": score,
                "epoch": epoch,
                "evaluation": path.relative_to(self.store.path).as_posix(),
            }
            state["best"] = best
        state["evaluation_refs"] = [
            *state["evaluation_refs"],
            {
                "epoch": epoch,
                "global_step": state["global_step"],
                "status": summary["status"],
                "path": path.relative_to(self.store.path).as_posix(),
                "best": best,
                "summary_sha256": file_hash(path / "summary.json"),
                "evaluation_sha256": file_hash(path / "evaluation.json"),
                "cumulative_train_seconds": state["cumulative_train_seconds"],
                "cumulative_gpu_allocated_seconds": self.allocation_seconds(),
                "gpu_allocation_lower_bound": state["gpu_allocation_lower_bound"],
            },
        ]
        state["pending_checkpoint"] = None
        self._publish_epoch(summary["evaluation_seconds"])
        self.commit()
        if self.recipe["mode"] == "formal":
            psnr = decode_score(score)
            display = f"{psnr:.4f} dB" if psnr is not None else "unavailable"
            suffix = "" if summary["benchmark_valid"] else " (completed_invalid)"
            print(
                f"epoch {epoch}/{self.budget['epochs']} GoPro PSNR: {display}{suffix}",
                file=sys.stderr,
                flush=True,
            )
        self.history.evaluation(summary, epoch, best)
        self._plot()

    def _finalize(self):
        from diconat.reporting.aggregate import final_report

        state = self.state
        formal = self.recipe["mode"] == "formal"
        if (
            formal
            and self.recipe["experiment"] == "baseline"
            and state["hide_evaluation"] is None
        ):
            best = state["best"]
            if best is None:
                state["hide_evaluation"] = {"status": "not_evaluated_no_valid_best"}
            else:
                directory, _ = self.store.select("best_gopro")
                original = cpu_snapshot(self.model.state_dict())
                try:
                    self.model.load_state_dict(
                        read_state(directory / "state.pt")["model"]
                    )
                    path, summary = self._evaluation("hide_test", best, "final")
                finally:
                    self.model.load_state_dict(original)
                if summary["status"] == "partial":
                    return False
                state["hide_evaluation"] = {
                    "status": summary["status"],
                    "path": path.relative_to(self.store.path).as_posix(),
                    "evaluation_id": summary["evaluation_id"],
                    "checkpoint_id": best["checkpoint_id"],
                    "summary_sha256": file_hash(path / "summary.json"),
                    "evaluation_sha256": file_hash(path / "evaluation.json"),
                }
            self.commit()
        reasons = protocol_failures(state, self.recipe, self.count)
        # Publish reports before FINISHED so report I/O can be retried without another evaluation.
        manifest = self.commit()
        final_report(self.store.path, self.recipe, state, reasons)
        plot = self._plot(strict=True)
        if (
            not plot["history_complete"]
            or plot["completed_epochs"] != self.budget["epochs"]
        ):
            reasons.append("Canonical epoch history is incomplete")
            final_report(self.store.path, self.recipe, state, reasons)
        state["phase"] = FINISHED
        state["terminal_reasons"] = reasons
        state["reporting_history_source"] = manifest["checkpoint_id"]
        self.commit()
        self.store.set_run(
            training_complete=True,
            protocol_complete=not reasons,
            protocol_failure_reasons=reasons,
            reporting_history_source=manifest["checkpoint_id"],
        )
        return True

    def _plot(self, strict=False):
        from diconat.reporting.curves import plot_run

        try:
            return plot_run(self.store.path, blocking=strict)
        except BlockingIOError:
            if strict:
                raise
            self.store.event(
                self.attempt,
                "REPORTING_DEFERRED",
                reason="Another plot is being published",
            )
            return None
        except (OSError, ValueError, RuntimeError) as error:
            self.store.event(self.attempt, "REPORTING_ERROR", reason=str(error))
            if strict:
                raise
            return None

    def run(self):
        if self.current_checkpoint is None:
            self.commit()
        while self.state["phase"] != FINISHED and not self.stop.requested():
            phase = self.state["phase"]
            if phase == TRAIN:
                self._train_epoch()
            elif phase == EPOCH_FINALIZE_PENDING:
                self._finalize_epoch()
            elif phase == EVAL_PENDING:
                self._evaluate_gopro()
            elif phase == TRAINING_COMPLETE:
                self._finalize()
        if self.state["phase"] != FINISHED:
            self.commit()
            self.store.event(self.attempt, "STOPPED", reason=self.stop.reason)
            self.stop.consume()
            self._plot()
            return "STOPPED"
        return "FINISHED"


def _execute(
    store,
    attempt,
    directory,
    machine,
    recipe,
    execution,
    data,
    device,
    model,
    state=None,
):
    history = History(store.path, directory, machine["monitoring"])
    started = time.monotonic()
    stop = StopController(store.path, store.path.name, attempt, machine["session"])
    status, reason = "FAILED", None
    try:
        with stop:
            trainer = Trainer(
                store,
                recipe,
                machine,
                execution,
                data,
                device,
                model,
                history,
                stop,
                state,
            )
            status = trainer.run()
            reason = stop.reason
    except (Exception, KeyboardInterrupt) as error:
        reason = str(error) or type(error).__name__
        store.event(attempt, "ERROR", reason=reason)
        raise
    finally:
        try:
            history.close()
        finally:
            _close_attempt(store, directory, status, reason, time.monotonic() - started)
    return store.path, status != "FINISHED" or store.get_run()["protocol_complete"]


def start_training(machine, experiment, mode):
    recipe = resolve_recipe(experiment, mode)
    data = data_inputs(machine, recipe)
    device = configure_torch(machine)
    formal = mode == "formal"
    execution = collect(device, formal=formal)
    approval = (
        require_approval(
            machine, execution, scientific_identity(recipe, data.hashes), data.hashes
        )
        if formal
        else None
    )
    model = build_model(recipe)
    initial = _model_hash(model)
    run_id = f"{experiment}_s{recipe['training']['seed']}_{unique_id()}"
    root = Path(machine["paths"]["output_root"])
    run = root / mode / experiment / run_id if formal else root / mode / run_id
    run.mkdir(parents=True)
    store = RunStore(run)
    attempt = unique_id()
    with store.writer(attempt_id=attempt):
        _write_provenance(store, recipe, execution, approval, data, initial, model)
        directory = _open_attempt(
            store, attempt, machine, execution, approval, "new", None
        )
        store.event(
            attempt, "TRAIN_STARTED", scientific_hash=store.get_run()["scientific_hash"]
        )
        return _execute(
            store, attempt, directory, machine, recipe, execution, data, device, model
        )


def resume_training(run, machine, compatibility):
    from diconat.config import load_yaml

    store = RunStore(run)
    run_metadata = store.get_run()
    recipe = load_yaml(store.path / "config.resolved.yaml")
    if file_hash(store.path / "config.resolved.yaml") != run_metadata[
        "config_sha256"
    ] or recipe != resolve_recipe(run_metadata["experiment"], run_metadata["mode"]):
        raise ValueError("Resolved configuration differs from the original run")
    data = data_inputs(machine, recipe, store.path / "manifests")
    if scientific_identity(recipe, data.hashes) != run_metadata["scientific_hash"]:
        raise ValueError("Scientific identity differs from the original run")
    device = configure_torch(machine)
    formal = recipe["mode"] == "formal"
    execution = collect(device, formal=formal)
    approval = (
        require_approval(
            machine, execution, run_metadata["scientific_hash"], data.hashes
        )
        if formal
        else None
    )
    attempt = unique_id()
    with store.writer(attempt_id=attempt):
        directory = store.path / "attempts" / attempt
        directory.mkdir(parents=True)
        checkpoint, manifest = store.recover_latest(attempt)
        saved = read_state(checkpoint / "state.pt")
        previous_fingerprint = saved["execution_fingerprint"]
        different = digest(execution) != previous_fingerprint
        if compatibility == "strict" and different:
            raise RuntimeError(
                "Execution fingerprint changed. A validated migrated resume is required."
            )
        if compatibility == "strict" and not formal:
            # Smoke/pilot can exercise the strict check; bitwise claims require G5 evidence.
            compatibility = "strict_unverified"
        if saved["scientific_hash"] != run_metadata["scientific_hash"]:
            raise ValueError("Checkpoint scientific identity differs")
        if saved["config_sha256"] != run_metadata["config_sha256"]:
            raise ValueError("Checkpoint resolved configuration differs")
        if saved["phase"] == FINISHED:
            reasons = saved["terminal_reasons"]
            store.reconcile_best(saved["best"])
            store.set_run(
                status="FINISHED",
                training_complete=True,
                protocol_complete=not reasons,
                protocol_failure_reasons=reasons,
                reporting_history_source=saved["reporting_history_source"],
            )
            return store.path, not reasons
        if not store.path.is_relative_to(
            Path(machine["paths"]["output_root"]).resolve()
        ):
            raise ValueError("Run is outside the destination output root")
        if run_metadata["status"] in ("RUNNING", "FAILED"):
            saved["gpu_allocation_lower_bound"] = True
        store.reconcile_best(saved["best"])
        directory = _open_attempt(
            store,
            attempt,
            machine,
            execution,
            approval,
            compatibility,
            manifest["checkpoint_id"],
        )
        store.event(
            attempt,
            "MIGRATED" if different else "TRAIN_RESUMED",
            from_fingerprint=previous_fingerprint,
            to_fingerprint=digest(execution),
            checkpoint_id=manifest["checkpoint_id"],
        )
        return _execute(
            store,
            attempt,
            directory,
            machine,
            recipe,
            execution,
            data,
            device,
            build_model(recipe),
            saved,
        )
