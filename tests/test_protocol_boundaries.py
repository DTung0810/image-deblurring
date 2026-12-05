import math

import numpy as np
import pytest
import torch

from diconat.config import resolve_recipe
from diconat.engine.state import (
    EPOCH_FINALIZE_PENDING,
    EVAL_PENDING,
    FINISHED,
    TRAINING_COMPLETE,
    new_epoch,
    protocol_failures,
    validate_state,
)
from diconat.engine.trainer import build_optimizer
from diconat.evaluation.metrics import decode_score, encode_score


def test_step_lr_resume_near_milestone():
    recipe = resolve_recipe("baseline", "formal")
    model = torch.nn.Linear(1, 1)
    adam, lr = build_optimizer(model, recipe)
    for _ in range(499):
        adam.step()
        lr.step()
    assert adam.param_groups[0]["lr"] == 1e-4
    saved_adam, saved_lr = adam.state_dict(), lr.state_dict()
    adam.step()
    lr.step()
    assert adam.param_groups[0]["lr"] == 5e-5
    backup_adam, backup_lr = build_optimizer(model, recipe)
    backup_adam.load_state_dict(saved_adam)
    backup_lr.load_state_dict(saved_lr)
    backup_adam.step()
    backup_lr.step()
    assert backup_adam.param_groups[0]["lr"] == 5e-5
    assert backup_lr.state_dict() == lr.state_dict()


def test_final_epoch_phases_and_strict_cursor():
    recipe = resolve_recipe("baseline", "formal")
    recipe["budget"].update(epochs=1, evaluation_every=1)
    state = {
        "schema": "training_state_v1",
        "completed_epochs": 0,
        "global_step": 0,
        "manifest_hashes": {"gopro_train": "fixture"},
        "numpy_version": np.__version__,
        "base_seed": 100,
        "shuffle_rng": "diconat-shuffle-v1",
        "crop_rng": "diconat-crop-v1",
    }
    new_epoch(state, 7, 100, position=0)
    validate_state(state, recipe, 7, state["manifest_hashes"])
    state.update(global_step=2, next_sample_position=7, phase=EPOCH_FINALIZE_PENDING)
    state["partial_epoch"].update(samples=7, updates=2)
    validate_state(state, recipe, 7, state["manifest_hashes"])
    for phase in (EVAL_PENDING, TRAINING_COMPLETE, FINISHED):
        state.update(phase=phase, completed_epochs=1)
        validate_state(state, recipe, 7, state["manifest_hashes"])
    state["completed_epochs"] = 2
    with pytest.raises(ValueError):
        validate_state(state, recipe, 7, state["manifest_hashes"])


def test_perfect_psnr_is_valid_and_json_safe():
    perfect = encode_score(math.inf)
    assert perfect == {"value": None, "status": "positive_infinity"}
    assert decode_score(perfect) > decode_score(encode_score(100))
    assert decode_score(perfect) >= decode_score(perfect)
    assert decode_score(encode_score(None, "undefined_reference_information")) is None


def test_formal_completion_requires_all_scheduled_results_and_valid_hide():
    recipe = resolve_recipe("baseline", "formal")
    assert recipe["budget"]["evaluation_every"] == 200
    assert recipe["evaluation"]["every_epochs"] == 200
    refs = [
        {"epoch": epoch, "status": "completed_valid"} for epoch in range(200, 3001, 200)
    ]
    state = {
        "completed_epochs": 3000,
        "global_step": 1578000,
        "evaluation_refs": refs,
        "best": {"checkpoint_id": "best"},
        "hide_evaluation": {
            "checkpoint_id": "best",
            "status": "completed_valid",
        },
    }
    assert protocol_failures(state, recipe, 2103) == []
    assert protocol_failures(state | {"evaluation_refs": refs[:-1]}, recipe, 2103)
    refs[0]["status"] = "completed_invalid"
    assert protocol_failures(state, recipe, 2103) == [
        "Expected 15 valid scheduled GoPro evaluations, got 14"
    ]
    reasons = protocol_failures(
        state | {"best": None, "hide_evaluation": None}, recipe, 2103
    )
    assert "HIDE: not_evaluated" in reasons
