"""Final result tables and explicit six-experiment run selection."""

import csv
from pathlib import Path

from diconat.config import EXPERIMENTS, load_yaml
from diconat.engine.run_store import RunStore
from diconat.evaluation.metrics import NAMES, decode_score
from diconat.io import (
    atomic_bytes,
    file_hash,
    read_json,
    unique_id,
    within,
    write_csv,
    write_json,
)
from diconat.reporting.curves import (
    EPOCH_COLUMNS,
    EVAL_COLUMNS,
    METRIC_LABELS,
    reconstruct,
)


def _paper():
    with Path("references/paper_results.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        return {
            (row["experiment"], row["dataset"]): row for row in csv.DictReader(stream)
        }


def _result(run, recipe, relative, selected_epoch):
    store = RunStore(run)
    metadata = store.get_run()
    directory = within(store.path, relative)
    evaluation = read_json(directory / "evaluation.json")
    summary = read_json(directory / "summary.json")
    return {
        "experiment": recipe["experiment"],
        "run_id": metadata["run_id"],
        "seed": metadata["seed"],
        "selected_checkpoint": evaluation["checkpoint"]["checkpoint_id"],
        "selected_epoch": selected_epoch,
        "dataset": evaluation["dataset"],
        "split": "test",
        "num_images": summary["num_images"],
        **{metric: decode_score(summary["means"][metric]) for metric in NAMES},
        "parameters": metadata["parameter_count"],
        "scientific_hash": metadata["scientific_hash"],
        "dataset_hash": evaluation["dataset_hash"],
        "protocol_hash": evaluation["protocol_hash"],
        "code_commit": read_json(store.path / "provenance/code.json").get("commit"),
        "execution_fingerprint": evaluation["execution_fingerprint"],
        "backend": recipe["model"]["backend"],
        "deviations": ", ".join(
            item["id"] for item in recipe["assumptions"] if item["label"] == "ASSUMED"
        ),
        "evaluation_id": summary["evaluation_id"],
        "status": summary["status"],
        "checkpoint_manifest_sha256": evaluation["checkpoint"]["manifest_sha256"],
    }


def final_report(run, recipe, state, reasons):
    run = Path(run)
    rows = []
    best, hide = state["best"], state["hide_evaluation"]
    if best:
        rows.append(_result(run, recipe, best["evaluation"], best["epoch"]))
    if hide and hide.get("path"):
        rows.append(_result(run, recipe, hide["path"], best["epoch"]))
    for row in rows:
        row.update(
            completed_epochs=state["completed_epochs"], global_step=state["global_step"]
        )
    write_csv(run / "reports/final_metrics.csv", rows)
    lines = [
        "# DiCoNAT reproduction report",
        "",
        f"Run **{run.name}**",
        f"Experiment **{recipe['experiment']}**, mode **{recipe['mode']}**, seed {recipe['training']['seed']}.",
        f"Completed epochs **{state['completed_epochs']}**, optimizer updates **{state['global_step']}**.",
        f"Protocol status **{'incomplete' if reasons else 'complete'}**.",
        "",
        f"GoPro evaluation interval in completed epochs **{recipe['budget']['evaluation_every']}**.",
        "GoPro uses the stored blur_gamma variant. GoPro test is used for checkpoint selection "
        "and evaluation. HIDE uses the GoPro-selected baseline without fine-tuning.",
        "The five metrics are calculated per image and averaged at native resolution.",
        "",
        "| Dataset | Best epoch | PSNR | SSIM3D | MS-SSIM | VIF | MSE | Paper PSNR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    paper = _paper()
    for row in rows:
        paper_row = paper[(row["experiment"], row["dataset"])]
        values = " | ".join(
            "undefined" if row[key] is None else str(row[key]) for key in NAMES
        )
        lines.append(
            f"| {row['dataset']} | {row['selected_epoch']} | {values} | {paper_row['psnr']} |"
        )
    if reasons:
        lines += [
            "",
            "## Protocol diagnostics",
            "",
            *[f"- {reason}" for reason in reasons],
        ]
    lines += ["", "## Decisions and evidence", ""]
    lines.extend(
        f"- {item['id']} ({item['label']}) {item['decision']} ({item['source']})."
        for item in recipe["assumptions"]
    )
    lines += [
        "",
        "The source, environment lock and any formal approval are in provenance and attempts. "
        "Resume evidence is referenced by the formal G5 report. History, resource timing and figures "
        "are in reports/curves. A single seed supplies no variance estimate or significance test.",
    ]
    atomic_bytes(
        run / "reports/reproduction_report.md",
        ("\n".join(lines) + "\n").encode("utf-8"),
    )


def compare(selection_file):
    from diconat.reporting.figures import figure

    selection_file = Path(selection_file).resolve()
    selection = read_json(selection_file)
    choices = selection["runs"]
    if len(choices) != len(EXPERIMENTS) or {
        choice["experiment"] for choice in choices
    } != set(EXPERIMENTS):
        raise ValueError(
            "Selection must specify baseline and the five ablations exactly once"
        )
    selected, main, ablations, epochs, evaluations = [], [], [], [], []
    output_root = None
    for choice in choices:
        run = (selection_file.parent / choice["run"]).resolve()
        run_meta = read_json(run / "run.json")
        recipe = load_yaml(run / "config.resolved.yaml")
        if (run_meta["run_id"], recipe["experiment"], recipe["mode"]) != (
            choice["run_id"],
            choice["experiment"],
            "formal",
        ):
            raise ValueError(f"Incompatible comparison run: {run}")
        info, epoch_rows, eval_rows = reconstruct(run)
        chosen = next(
            (
                row
                for row in eval_rows
                if row["evaluation_id"] == choice["evaluation_id"]
                and row["checkpoint_id"] == choice["checkpoint_id"]
                and row["benchmark_valid"]
            ),
            None,
        )
        if chosen is None:
            raise ValueError(
                f"Selection lacks a valid committed GoPro evaluation: {run}"
            )
        store = RunStore(run)
        _, checkpoint = store.select("latest")
        best = checkpoint["best"]
        if (
            best["checkpoint_id"] != chosen["checkpoint_id"]
            or best["epoch"] != chosen["epoch"]
        ):
            raise ValueError(f"Selected GoPro evaluation is not the run's best: {run}")
        result = _result(run, recipe, best["evaluation"], chosen["epoch"])
        result.update(
            completed_epochs=checkpoint["completed_epochs"],
            global_step=checkpoint["global_step"],
        )
        if recipe["experiment"] == "baseline":
            output_root = run.parents[2]
            main.append(result)
            hide = checkpoint["hide_evaluation"]
            if hide and hide.get("path"):
                if choice.get("hide_evaluation_id") != hide["evaluation_id"]:
                    raise ValueError(
                        "Select the committed baseline HIDE evaluation explicitly"
                    )
                main.append(
                    _result(run, recipe, hide["path"], chosen["epoch"])
                    | {
                        "completed_epochs": checkpoint["completed_epochs"],
                        "global_step": checkpoint["global_step"],
                    }
                )
        else:
            ablations.append(result)
        epochs.extend(epoch_rows)
        evaluations.extend(eval_rows)
        selected.append(info)
    gopro = [row for row in main + ablations if row["dataset"] == "gopro"]
    if (
        len({(row["dataset_hash"], row["protocol_hash"], row["seed"]) for row in gopro})
        != 1
    ):
        raise ValueError("GoPro data, metrics and seed must match across the selection")
    output = output_root / "comparisons" / unique_id()
    figures = output / "figures"
    write_json(output / "selection.json", selection)
    write_csv(output / "main_results.csv", main)
    write_csv(output / "ablation_results.csv", ablations)
    write_csv(output / "convergence_epoch.csv", epochs, EPOCH_COLUMNS)
    write_csv(output / "convergence_evaluation.csv", evaluations, EVAL_COLUMNS)
    reference = _paper()
    baseline = next(row for row in main if row["dataset"] == "gopro")
    deltas = []
    for row in main + ablations:
        paper = reference[(row["experiment"], row["dataset"])]
        for metric in NAMES:
            value = row[metric]
            reported = float(paper[metric])
            delta_baseline = None
            if (
                row["dataset"] == "gopro"
                and value is not None
                and value != baseline[metric]
            ):
                delta_baseline = value - baseline[metric]
            elif row["dataset"] == "gopro" and value is not None:
                delta_baseline = 0.0
            deltas.append(
                {
                    "experiment": row["experiment"],
                    "dataset": row["dataset"],
                    "metric": metric,
                    "measured": value,
                    "paper": reported,
                    "delta_vs_paper": (value - reported if value is not None else None),
                    "delta_vs_baseline": delta_baseline,
                    "paper_source": paper["source_location"],
                }
            )
    write_csv(output / "delta_vs_paper.csv", deltas)
    incomplete = any(
        info["partial"] or not info["history_complete"] for info in selected
    )
    title = "DiCoNAT · six formal configurations" + (" · partial" if incomplete else "")

    def traces(rows, x_key, y_key):
        result = []
        for experiment in EXPERIMENTS:
            group = [row for row in rows if row["experiment"] == experiment]
            xs = [
                None
                if x_key == "gpu_hours" and row["gpu_allocation_lower_bound"]
                else row.get(x_key)
                for row in group
            ]
            ys = [
                row[y_key] if row.get("benchmark_valid", True) else None
                for row in group
            ]
            result.append((experiment, xs, ys))
        return result

    for metric, label in METRIC_LABELS.items():
        figure(
            figures,
            f"convergence_{metric}",
            title,
            "Epoch",
            label,
            traces(evaluations, "epoch", metric),
            marked=True,
        )
    figure(
        figures,
        "convergence_pixel_loss",
        title,
        "Epoch",
        "Pixel L1",
        traces(epochs, "epoch", "pixel_loss_mean"),
    )
    figure(
        figures,
        "convergence_best_psnr",
        title,
        "Epoch",
        "Best PSNR (dB)",
        traces(evaluations, "epoch", "best_psnr_so_far"),
        steps=True,
    )
    figure(
        figures,
        "psnr_vs_updates",
        title,
        "Optimizer updates",
        "PSNR (dB)",
        traces(evaluations, "global_step", "psnr"),
        marked=True,
    )
    gpu_rows = [
        row | {"gpu_hours": row["cumulative_gpu_allocated_seconds_at_eval"] / 3600}
        for row in evaluations
    ]
    figure(
        figures,
        "psnr_vs_gpu_time",
        title,
        "GPU allocation (hours)",
        "PSNR (dB)",
        traces(gpu_rows, "gpu_hours", "psnr"),
        marked=True,
    )
    figure(
        figures,
        "ablation_comparison",
        title,
        "Configuration index (see legend)",
        "Best GoPro PSNR (dB)",
        [
            (row["experiment"], [EXPERIMENTS.index(row["experiment"])], [row["psnr"]])
            for row in gopro
        ],
        marked=True,
    )
    write_json(
        output / "convergence_manifest.json",
        {
            "runs": selected,
            "partial": incomplete,
            "timing_omits_lower_bounds": True,
            "dataset_hash": baseline["dataset_hash"],
            "metric_protocol_hash": baseline["protocol_hash"],
            "curve_inputs": {
                name: file_hash(output / name)
                for name in ("convergence_epoch.csv", "convergence_evaluation.csv")
            },
        },
    )
    atomic_bytes(
        output / "report.md",
        (
            "# DiCoNAT comparison\n\n"
            "The selected configurations share the GoPro split, seed and metric protocol. "
            "The tables report measured and published scores separately. "
            "The comparisons use observed evaluations, and timing gaps mark unavailable measurements. "
            "The single seed does not establish statistical significance.\n"
        ).encode("utf-8"),
    )
    return output
