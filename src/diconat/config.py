"""Resolve machine and experiment configuration without importing CUDA."""

import copy
import math
import re
from pathlib import Path

import yaml

from diconat.io import canonical_bytes, digest

EXPERIMENTS = (
    "baseline",
    "rotation0",
    "one_stage",
    "no_bottleneck",
    "attention_swap",
    "no_fft",
)
MODES = ("smoke", "pilot", "formal")
CONFIG_ROOT = Path("configs")
ENVIRONMENT = {"PYTHONHASHSEED": "100", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
DECISIONS = (
    (
        "A01",
        "REFERENCE_DERIVED",
        "6/6/6 encoder ResBlocks; widths 32/64/128",
        "spec A.2/A.5",
    ),
    (
        "A02",
        "SOURCE_CONFLICT",
        "Attention and gate before DMFN",
        "paper Eq.19–22 vs Figure 2",
    ),
    (
        "A03",
        "REFERENCE_DERIVED",
        "ResBlock, Conv1D gate, explicit LN and projection policies",
        "spec A.2/A.3",
    ),
    (
        "A04",
        "REFERENCE_DERIVED",
        "NATTEN 0.14.6 RPB and border semantics, local first",
        "spec A.4",
    ),
    (
        "A04-backend",
        "PROJECT_DECISION",
        "Eager FP32 Torch-native unfused RPB",
        "spec A.4.6",
    ),
    (
        "A05",
        "ASSUMED",
        "Transposed-conv upsampling, linear skip and residual projections",
        "spec A.2/A.5",
    ),
    (
        "A06",
        "ASSUMED",
        "RGB FP32, deterministic paired random crop, no augmentation",
        "spec 6.4–6.5",
    ),
    ("A07", "ASSUMED", "Stored GoPro blur_gamma for both splits", "spec 6.4"),
    ("A08", "ASSUMED", "Swap complete stacks at the same resolution", "spec A.6"),
    (
        "A09-I",
        "REFERENCE_DERIVED",
        "Pinned construction and initialization order",
        "spec A.7",
    ),
    (
        "A09-E",
        "PROJECT_DECISION",
        "Pinned execution stack and deterministic flags",
        "spec 5.8/10.5",
    ),
    ("A05-sum", "ASSUMED", "Residual sum left associated in FP32", "spec A.5"),
    ("E01", "ASSUMED", "CPU FP64 metrics except PIQ CPU FP32", "spec 12.2"),
)


class ConfigError(ValueError):
    pass


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ConfigError(f"Duplicate or invalid YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_yaml(path):
    try:
        value = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=StrictLoader)
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: {error}") from error
    if not isinstance(value, dict):
        raise ConfigError(f"Expected a mapping in {path}")
    return value


def merge_checked(defaults, overrides, namespace="config"):
    if not isinstance(overrides, dict):
        raise ConfigError(f"{namespace} must be a mapping")
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        field = f"{namespace}.{key}"
        if key not in defaults:
            raise ConfigError(f"Unknown field {field}")
        default = defaults[key]
        if isinstance(default, dict):
            result[key] = merge_checked(default, value, field)
            continue
        if default is not None and type(value) is not type(default):
            raise ConfigError(f"{field} expects {type(default).__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{field} must be finite")
        result[key] = copy.deepcopy(value)
    return result


def _require_exact(filename, expected):
    value = load_yaml(CONFIG_ROOT / filename)
    if canonical_bytes(value) != canonical_bytes(expected):
        raise ConfigError(
            f"{filename} differs from the locked diconat_ref_v3_1 protocol"
        )
    return value


def resolve_recipe(experiment, mode):
    if experiment not in EXPERIMENTS or mode not in MODES:
        raise ConfigError("Unknown experiment or mode")
    base = _require_exact(
        "base.yaml", {"schema_version": 1, "protocol_id": "diconat_ref_v3_1"}
    )
    model = _require_exact(
        "model/diconat.yaml",
        {
            "stages": 2,
            "rotation_angle": 90,
            "bottleneck_fusion": "sum",
            "attention_swap": False,
            "encoder": {
                level: {"channels": width, "resblocks": 6}
                for level, width in zip(("shallow", "middle", "deep"), (32, 64, 128))
            },
            "decoder": {
                level: {
                    "channels": width,
                    "dinat_blocks": blocks,
                    "heads": heads,
                    "dilations": [1, dilation] * (blocks // 2),
                }
                for level, width, blocks, heads, dilation in (
                    ("deep", 128, 8, 8, 9),
                    ("middle", 64, 6, 4, 18),
                    ("shallow", 32, 4, 2, 36),
                )
            },
            "kernel_size": 3,
            "head_dim": 16,
            "layer_norm_eps": 1e-5,
            "gate_kernel_size": 3,
            "dmfn_expansion": 1,
            "relative_position_bias": True,
            "skip_activation": False,
            "initialization": "torch_2_8_cpu_fp32_a09",
            "backend": "torch_native_unfused_rpb",
        },
    )
    data = {
        "gopro": _require_exact(
            "data/gopro.yaml",
            {
                "train_split": "train",
                "test_split": "test",
                "train_count": 2103,
                "test_count": 1111,
                "blur_variant": "blur_gamma",
                "sharp_directory": "sharp",
                "crop_size": 256,
                "augment": False,
                "decoder_version": "11.3.0",
                "shuffle_rng": "diconat-shuffle-v1",
                "crop_rng": "diconat-crop-v1",
            },
        ),
        "hide": _require_exact(
            "data/hide.yaml",
            {
                "test_count": 2025,
                "blur_variant": "hide_original",
                "sharp_directory": "GT",
                "test_split": "test",
                "test_directories": ["test-close-ups", "test-long-shot"],
                "decoder_version": "11.3.0",
            },
        ),
    }
    train = _require_exact(
        "training/paper.yaml",
        {
            "epochs": 3000,
            "batch_size": 4,
            "drop_last": False,
            "seed": 100,
            "precision": "fp32",
            "amp": False,
            "accumulation": 1,
            "learning_rate": 1e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.0,
            "lr_step_epochs": 500,
            "lr_gamma": 0.5,
            "lambda_fft": 0.1,
            "fft_norm": "backward",
        },
    )
    evaluation = _require_exact(
        "evaluation/paper.yaml",
        {
            "batch_size": 1,
            "native_resolution": True,
            "padding": "reflect_bottom_right_4",
            "best_metric": "psnr",
            "tie_break": "later_epoch",
            "min_dimension": 161,
            "metrics": ["psnr", "ssim", "ms_ssim", "vif", "mse"],
            "ms_ssim_version": "0.8.0",
        },
    )
    overrides = {
        "rotation0": {"model": {"rotation_angle": 0}},
        "one_stage": {"model": {"stages": 1}},
        "no_bottleneck": {"model": {"bottleneck_fusion": "none"}},
        "attention_swap": {"model": {"attention_swap": True}},
        "no_fft": {"training": {"lambda_fft": 0.0}},
    }
    variant = _require_exact("experiments/baseline.yaml", {"model": {}, "training": {}})
    if experiment != "baseline":
        variant.update(
            _require_exact(
                f"experiments/{experiment}.yaml",
                {"extends": "baseline", **overrides[experiment]},
            )
        )
    model = merge_checked(model, variant["model"], "model")
    train = merge_checked(train, variant["training"], "training")
    epochs, train_limit, test_limit, cadence = {
        "smoke": (1, 7, 2, 1),
        "pilot": (2, 128, 16, 1),
        "formal": (3000, None, None, 200),
    }[mode]
    budget = _require_exact(
        f"modes/{mode}.yaml",
        {
            "epochs": epochs,
            "train_limit": train_limit,
            "gopro_limit": test_limit,
            "evaluation_every": cadence,
        },
    )
    return {
        **base,
        "model": model,
        "data": data,
        "training": train,
        "evaluation": evaluation | {"every_epochs": budget["evaluation_every"]},
        "experiment": experiment,
        "mode": mode,
        "budget": budget,
        "assumptions": [
            {"id": i, "label": label, "decision": value, "source": source}
            for i, label, value, source in DECISIONS
        ],
    }


def resolve_machine(path):
    defaults = {
        "machine_id": "local",
        "paths": {
            "gopro_root": "./GOPRO_dataset",
            "hide_root": "./HIDE_dataset",
            "output_root": "./outputs",
            "cache_root": "./data/cache",
        },
        "device": {"cuda_index": 0},
        "loader": {
            "num_workers": 4,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
        },
        "checkpoint": {
            "every_n_updates": 100,
            "every_n_seconds": 300,
            "keep_recent": 3,
        },
        "monitoring": {
            "tensorboard_enabled": True,
            "tensorboard_step_interval": 20,
            "curve_refresh_every_epochs": 10,
            "export_png": True,
            "export_svg": True,
        },
        "session": {"max_seconds": None, "stop_grace_seconds": 120},
    }
    runtime = load_yaml(CONFIG_ROOT / "runtime/default.yaml")
    if runtime.keys() != {"session", "monitoring", "checkpoint"}:
        raise ConfigError("Invalid runtime defaults")
    raw = load_yaml(path)
    if not {"machine_id", "paths"} <= raw.keys():
        raise ConfigError("Machine config requires machine_id and paths")
    machine = merge_checked(merge_checked(defaults, runtime), raw, "machine")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", machine["machine_id"]):
        raise ConfigError("Invalid machine_id")
    for key, value in machine["paths"].items():
        if not value.strip():
            raise ConfigError(f"paths.{key} must be nonempty")
        machine["paths"][key] = str(Path(value).expanduser().resolve())
    for category in ("device", "loader", "checkpoint", "monitoring", "session"):
        for key, value in machine[category].items():
            if type(value) is int and value < 0:
                raise ConfigError(f"{category}.{key} must be nonnegative")
    for key in ("tensorboard_step_interval", "curve_refresh_every_epochs"):
        if not machine["monitoring"][key]:
            raise ConfigError(f"monitoring.{key} must be positive")
    if machine["loader"]["prefetch_factor"] < 1:
        raise ConfigError("loader.prefetch_factor must be positive")
    maximum = machine["session"]["max_seconds"]
    if maximum is not None and (type(maximum) is not int or maximum <= 0):
        raise ConfigError("session.max_seconds must be null or a positive integer")
    if maximum is not None and maximum <= machine["session"]["stop_grace_seconds"]:
        raise ConfigError("session.max_seconds must exceed stop_grace_seconds")
    if not machine["loader"]["num_workers"]:
        machine["loader"].update(persistent_workers=False)
        machine["loader"].pop("prefetch_factor")
    return machine


def scientific_identity(recipe, manifest_hashes):
    return digest({"recipe": recipe, "manifests": manifest_hashes})
