"""Measure the real formal workload in an independent benchmark directory."""

import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from diconat.config import resolve_recipe, scientific_identity
from diconat.data.dataset import PairedDataset
from diconat.data.sampler import EpochBatchSampler, epoch_permutation
from diconat.engine.checkpoint import capture_rng, cpu_snapshot, read_state, write_state
from diconat.engine.trainer import build_optimizer, data_inputs
from diconat.evaluation.metrics import score_image
from diconat.evaluation.runner import evaluate, restore_native
from diconat.io import digest, unique_id, write_json
from diconat.losses.restoration import restoration_loss
from diconat.models.network import build_model
from diconat.provenance import collect, configure_torch
from diconat.tools.doctor import REQUIRED_CHECKS, report


def _timings(raw):
    return {
        "raw_seconds": raw,
        "median_seconds": float(np.median(raw)),
        "p95_seconds": float(np.quantile(raw, 0.95)),
    }


def _gpu_memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return {
        "free_bytes": free,
        "total_bytes": total,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _timed_cuda(device, operation):
    torch.cuda.synchronize(device)
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    wall = time.monotonic()
    start.record()
    result = operation()
    end.record()
    torch.cuda.synchronize(device)
    return result, time.monotonic() - wall, start.elapsed_time(end) / 1000


def benchmark(machine, experiment):
    recipe = resolve_recipe(experiment, "formal")
    device = configure_torch(machine)
    execution = collect(device)
    data = data_inputs(machine, recipe)
    root = (
        Path(machine["paths"]["output_root"])
        / "benchmarks"
        / f"{experiment}_{unique_id()}"
    )
    root.mkdir(parents=True)
    coverage = {
        "experiments": [experiment],
        "scientific_hashes": {experiment: scientific_identity(recipe, data.hashes)},
        "manifest_hashes": data.hashes,
    }
    notes = {
        "command": f"diconat benchmark --experiment {experiment}",
        "benchmark_path": str(root),
    }
    checks = {
        gate: dict.fromkeys(REQUIRED_CHECKS[gate], "NOT_RUN")
        for gate in ("G2", "G3", "G4")
    }
    error = None
    try:
        model = build_model(recipe).to(device)
        optimizer, scheduler = build_optimizer(model, recipe)
        count = sum(p.numel() for p in model.parameters())
        if count != 3_754_105 * recipe["model"]["stages"]:
            raise ValueError("Parameter count does not match the graph")
        shared_ids = [{id(p) for p in stage.parameters()} for stage in model.stages]
        if len(set().union(*shared_ids)) != sum(map(len, shared_ids)):
            raise ValueError("Stages unexpectedly share parameters")
        use_counts = {}
        hooks = [
            part.register_forward_hook(
                lambda module, _arguments, _output: use_counts.__setitem__(
                    id(module), use_counts.get(id(module), 0) + 1
                )
            )
            for stage in model.stages
            for part in (stage.encoder, stage.decoder)
        ]
        model.train()
        dataset = PairedDataset(
            data.roots["gopro_train"], data.records["gopro_train"], epoch=0
        )
        permutation = epoch_permutation(0, len(dataset))
        workers = torch.Generator().manual_seed(100)
        loader = DataLoader(
            dataset,
            batch_sampler=EpochBatchSampler(permutation, 0, 4),
            generator=workers,
            **machine["loader"],
        )
        iterator = iter(loader)

        def update(batch, expected):
            blur, sharp, _ = batch
            if tuple(blur.shape) != (expected, 3, 256, 256):
                raise ValueError("Wrong benchmark training workload")
            blur, sharp = blur.to(device), sharp.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(blur)
            loss = restoration_loss(
                prediction, sharp, recipe["training"]["lambda_fft"]
            )[-1]
            loss.backward()
            optimizer.step()
            return loss

        for step in range(5):
            loss = update(next(iterator), 4)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss in warm-up")
            if step == 0:
                for hook in hooks:
                    hook.remove()
                if len(use_counts) != 2 * len(model.stages) or set(
                    use_counts.values()
                ) != {2}:
                    raise ValueError("Branches did not reuse encoder/decoder modules")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        raw, compute, data_wait = [], [], []
        start_free = _gpu_memory(device)
        for _ in range(20):
            start = time.monotonic()
            batch = next(iterator)
            data_wait.append(time.monotonic() - start)
            loss, elapsed, cuda = _timed_cuda(device, partial(update, batch, 4))
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss in benchmark")
            raw.append(elapsed + data_wait[-1])
            compute.append(cuda)
        last_items = [dataset[index] for index in permutation[-3:]]
        blur, sharp = (
            torch.stack([item[index] for item in last_items]) for index in range(2)
        )
        loss = update((blur, sharp, ()), 3)
        tensors = [
            loss,
            *(p.detach() for p in model.parameters()),
            *(p.grad for p in model.parameters()),
        ]
        tensors.extend(
            value
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        if any(
            tensor is None or not torch.isfinite(tensor).all().item()
            for tensor in tensors
        ):
            raise FloatingPointError("Nonfinite gradients or Adam state")
        notes["training"] = {
            "warmup": 5,
            "updates": 20,
            "end_to_end": _timings(raw),
            "cuda_compute_window": _timings(compute),
            "data_wait": _timings(data_wait),
            "images_per_second": 80 / sum(raw),
            "parameter_count": count,
            "start_memory": start_free,
            "end_memory": _gpu_memory(device),
        }
        checks["G2"] = dict.fromkeys(REQUIRED_CHECKS["G2"], "PASS")
        del iterator, loader, tensors, loss, blur, sharp, batch
        notes["inference"], notes["evaluation"] = {}, {}
        model.eval()
        for name in (
            ("gopro_test", "hide_test") if experiment == "baseline" else ("gopro_test",)
        ):
            records = data.records[name]
            samples = PairedDataset(data.roots[name], records)
            representatives = {}
            for index, record in enumerate(records):
                shape = record["height"], record["width"]
                representatives.setdefault(shape, index)
            raw_shapes = []
            for shape, index in sorted(representatives.items()):
                image, target, sample_id = samples[index]
                image = image.unsqueeze(0).to(device)
                torch.cuda.reset_peak_memory_stats(device)
                restore_native(model, image)
                warm_memory = _gpu_memory(device)
                times = []
                for _ in range(3):
                    restored, wall, gpu = _timed_cuda(
                        device, partial(restore_native, model, image)
                    )
                    if tuple(restored.shape[-2:]) != shape:
                        raise ValueError("Inference changed native shape")
                    times.append((wall, gpu))
                scores, reasons = score_image(
                    restored.clamp(0, 1).cpu(), target.unsqueeze(0)
                )
                if reasons or any(
                    value is None or (not math.isfinite(value) and key != "psnr")
                    for key, value in scores.items()
                ):
                    raise ValueError(
                        f"Evaluation metrics invalid for {sample_id}: {reasons}"
                    )
                raw_shapes.append(
                    {
                        "shape": shape,
                        "sample_id": sample_id,
                        "warmup_memory": warm_memory,
                        "timing": _timings([pair[0] for pair in times]),
                        "cuda": _timings([pair[1] for pair in times]),
                        "memory": _gpu_memory(device),
                    }
                )
                del restored, image
            notes["inference"][name] = raw_shapes
            _, summary = evaluate(
                model,
                data.roots[name],
                records[:3],
                root,
                name.split("_")[0],
                {"benchmark": True},
                recipe["evaluation"],
                data.hashes[name],
                device,
                purpose="benchmark",
                execution_fingerprint=digest(execution),
            )
            if not summary["benchmark_valid"]:
                raise ValueError(f"Benchmark evaluation failed for {name}")
            notes["evaluation"][name] = summary
        checks["G3"] = dict.fromkeys(REQUIRED_CHECKS["G3"], "PASS")
        if experiment != "baseline":
            del checks["G3"]["native_hide"]
        saves, loads = [], []
        for index in range(3):
            path = root / f"checkpoint_benchmark_{index}.pt"
            start = time.monotonic()
            write_state(
                path,
                {
                    "model": cpu_snapshot(model.state_dict()),
                    "optimizer": cpu_snapshot(optimizer.state_dict()),
                    "scheduler": scheduler.state_dict(),
                    "permutation": torch.from_numpy(permutation),
                    "rng": capture_rng(workers),
                    "manifest_hashes": data.hashes,
                },
            )
            saves.append(time.monotonic() - start)
            start = time.monotonic()
            if "optimizer" not in read_state(path):
                raise ValueError("Checkpoint benchmark load failed")
            loads.append(time.monotonic() - start)
            path.unlink()
        notes["checkpoint_save"] = _timings(saves)
        notes["checkpoint_load"] = _timings(loads)
        notes["checkpoint_save_p95_seconds"] = notes["checkpoint_save"]["p95_seconds"]
        checks["G4"] = dict.fromkeys(REQUIRED_CHECKS["G4"], "PASS")
    except (OSError, ValueError, RuntimeError, FloatingPointError) as cause:
        error = str(cause)
        notes["error"] = error
        first = next(
            gate for gate, values in checks.items() if set(values.values()) != {"PASS"}
        )
        checks[first]["workload"] = "FAIL"
    evidence = {
        gate: str(
            report(
                machine,
                gate,
                execution,
                outcomes,
                details=notes,
                coverage=coverage,
                command=notes["command"],
            )
        )
        for gate, outcomes in checks.items()
    }
    output = root / "benchmark.json"
    write_json(
        output,
        {
            "experiment": experiment,
            "reports": evidence,
            "error": error,
            "results": notes,
        },
    )
    return output, error is None
