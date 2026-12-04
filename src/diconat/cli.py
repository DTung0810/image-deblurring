"""The diconat console entry point. GPU modules are imported only in command handlers."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from diconat.config import (
    ConfigError,
    ENVIRONMENT,
    EXPERIMENTS,
    MODES,
    load_yaml,
    resolve_machine,
)
from diconat.io import canonical_bytes, digest, file_hash


def _parser():
    parser = argparse.ArgumentParser(prog="diconat")
    commands = parser.add_subparsers(dest="command", required=True)
    specs = {
        "init-workspace": (True, False),
        "doctor": (True, False),
        "prepare-data": (True, False),
        "inspect-model": (False, False),
        "benchmark": (True, False),
        "train": (True, False),
        "status": (False, True),
        "stop": (False, True),
        "resume": (True, True),
        "evaluate": (True, True),
        "plot": (False, True),
        "compare": (False, False),
        "export": (False, True),
    }
    for name, (machine, run) in specs.items():
        command = commands.add_parser(name)
        if machine:
            command.add_argument("--machine", required=True, type=Path)
        if run:
            command.add_argument("--run", required=True, type=Path)
        if name in ("train", "benchmark", "inspect-model"):
            command.add_argument("--experiment", required=True, choices=EXPERIMENTS)
        if name in ("prepare-data", "evaluate"):
            command.add_argument("--dataset", required=True, choices=("gopro", "hide"))
        if name == "train":
            command.add_argument("--mode", required=True, choices=MODES)
        if name == "doctor":
            command.add_argument("--approve", action="store_true")
            command.add_argument("--gate-index", type=Path)
        if name == "stop":
            command.add_argument("--wait", action="store_true")
            command.add_argument("--timeout", type=int)
        if name == "resume":
            command.add_argument("--checkpoint", choices=("latest",), default="latest")
            command.add_argument(
                "--compatibility", choices=("strict", "migrated"), default="strict"
            )
        if name == "evaluate":
            command.add_argument("--checkpoint", required=True)
        if name == "export":
            command.add_argument("--checkpoint", default="best_gopro")
        if name == "compare":
            command.add_argument("--selection", required=True, type=Path)
    transfer = commands.add_parser("transfer").add_subparsers(
        dest="action", required=True
    )
    transfer.add_parser("export").add_argument("--run", required=True, type=Path)
    importing = transfer.add_parser("import")
    importing.add_argument("--bundle", required=True, type=Path)
    importing.add_argument("--machine", required=True, type=Path)
    return parser


def _manual_evaluation(args, machine):
    from diconat.config import scientific_identity
    from diconat.engine.checkpoint import read_state
    from diconat.engine.run_store import RunStore
    from diconat.engine.trainer import data_inputs
    from diconat.evaluation.runner import evaluate
    from diconat.models.network import build_model
    from diconat.provenance import collect, configure_torch

    store = RunStore(args.run)
    metadata = store.get_run()
    config_path = store.path / "config.resolved.yaml"
    if file_hash(config_path) != metadata["config_sha256"]:
        raise ValueError("Resolved configuration checksum mismatch")
    recipe = load_yaml(config_path)
    if args.dataset == "hide" and (
        recipe["experiment"],
        recipe["mode"],
        args.checkpoint,
    ) != ("baseline", "formal", "best_gopro"):
        raise ValueError(
            "HIDE requires the GoPro-selected checkpoint of the formal baseline"
        )
    data = data_inputs(machine, recipe, store.path / "manifests")
    if scientific_identity(recipe, data.hashes) != metadata["scientific_hash"]:
        raise ValueError("Evaluation data differs from the original run")
    device = configure_torch(machine)
    execution = collect(device)
    checkpoint, manifest = store.select(args.checkpoint)
    model = build_model(recipe)
    model.load_state_dict(read_state(checkpoint / "state.pt")["model"])
    name = f"{args.dataset}_test"
    result, summary = evaluate(
        model.to(device),
        data.roots[name],
        data.records[name],
        store.path,
        args.dataset,
        {
            key: manifest[key]
            for key in ("checkpoint_id", "manifest_sha256", "state_sha256")
        },
        recipe["evaluation"],
        data.hashes[name],
        device,
        purpose="manual",
        execution_fingerprint=digest(execution),
    )
    return result, summary["benchmark_valid"]


def _dispatch(args):
    name = args.command
    if name == "init-workspace":
        from diconat.tools.init_workspace import init_workspace

        return init_workspace(args.machine), True
    machine = resolve_machine(args.machine) if hasattr(args, "machine") else None
    if name in ("train", "resume"):
        from diconat.engine.trainer import resume_training, start_training

        return (
            start_training(machine, args.experiment, args.mode)
            if name == "train"
            else resume_training(args.run, machine, args.compatibility)
        )
    if name == "doctor":
        from diconat.tools.doctor import approve, doctor

        return (
            (approve(machine, args.gate_index), True)
            if args.approve
            else doctor(machine)
        )
    if name == "prepare-data":
        from diconat.tools.prepare_data import prepare_data

        return prepare_data(machine, args.dataset), True
    if name == "inspect-model":
        from diconat.tools.inspect_model import inspect_model

        return inspect_model(args.experiment), True
    if name == "benchmark":
        from diconat.tools.benchmark import benchmark

        return benchmark(machine, args.experiment)
    if name in ("status", "stop"):
        from diconat.engine.control import request_stop
        from diconat.engine.run_store import RunStore

        store = RunStore(args.run)
        if name == "stop":
            return request_stop(
                store, wait=args.wait, timeout=args.timeout or 120
            ), True
        status = store.get_run()
        try:
            pointer = store.pointer("latest")
            status["latest"] = pointer
            from diconat.io import read_json, within

            path = (
                within(store.path / "checkpoints", pointer["checkpoint_id"])
                / "manifest.json"
            )
            if file_hash(path) != pointer["manifest_sha256"]:
                raise ValueError("Latest manifest checksum mismatch")
            manifest = read_json(path)
            status["checkpoint"] = {
                key: manifest[key]
                for key in ("global_step", "phase", "completed_epochs")
            }
        except FileNotFoundError:
            status["latest"] = None
        status["writer_active"] = store.writer_active()
        print(canonical_bytes(status).decode("utf-8"))
        return None, True
    if name == "evaluate":
        return _manual_evaluation(args, machine)
    if name == "plot":
        from diconat.reporting.curves import plot_run

        info = plot_run(args.run)
        return args.run / "reports/curves/history_manifest.json", info[
            "history_complete"
        ]
    if name == "compare":
        from diconat.reporting.aggregate import compare

        return compare(args.selection), True
    if name == "export":
        from diconat.tools.export_model import export_model

        return export_model(args.run, args.checkpoint), True
    if name == "transfer":
        from diconat.tools.transfer import export_run, import_run

        return (
            export_run(args.run)
            if args.action == "export"
            else import_run(args.bundle, machine)
        ), True
    raise RuntimeError(f"Unhandled command {name}")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "doctor" and args.approve != (args.gate_index is not None):
        parser.error("--approve and --gate-index must be used together")
    if (
        args.command == "stop"
        and args.timeout is not None
        and (not args.wait or args.timeout <= 0)
    ):
        parser.error("--timeout requires --wait and a positive number of seconds")
    if (
        args.command in ("resume", "train", "evaluate", "benchmark", "doctor")
        and argv is None
    ):
        if any(os.environ.get(key) != value for key, value in ENVIRONMENT.items()):
            os.execve(
                sys.executable,
                [sys.executable, "-m", "diconat.cli", *sys.argv[1:]],
                dict(os.environ, **ENVIRONMENT),
            )
    try:
        path, success = _dispatch(args)
        if path is not None:
            print(Path(path).resolve())
        return 0 if success else 1
    except ConfigError as error:
        print(f"diconat: {error}", file=sys.stderr)
        return 2
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
        FloatingPointError,
        subprocess.SubprocessError,
    ) as error:
        print(f"diconat: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("diconat: interrupted before completion", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
