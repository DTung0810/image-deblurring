import pytest
import yaml

from diconat.config import resolve_recipe
from diconat.io import atomic_bytes, write_json

from test_checkpoint_commit import fixture_store


def history_fixture(tmp_path):
    store, history, state = fixture_store(tmp_path)
    run = store.path
    recipe = resolve_recipe("baseline", "smoke")
    atomic_bytes(run / "config.resolved.yaml", yaml.safe_dump(recipe).encode())
    write_json(
        run / "run.json",
        {
            "run_id": "fixture",
            "experiment": "baseline",
            "mode": "smoke",
            "status": "STOPPED",
            "scientific_hash": "fixture",
        },
    )
    return store, history, state


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="Linux writer locks")
def test_weighted_history_and_rollback(tmp_path):
    from diconat.reporting.curves import plot_run, reconstruct

    store, history, state = history_fixture(tmp_path)

    def step(number, count, cursor, loss):
        history.append(
            "train_steps",
            {
                "global_step": number,
                "epoch_index": 0,
                "batch_size_actual": count,
                "next_sample_position": cursor,
                "attempt_id": "fixture_attempt",
                "pixel_loss": loss,
                "fft_loss_raw": loss,
                "fft_loss_weighted": loss * 0.1,
                "total_loss": loss * 1.1,
            },
        )

    with store.writer():
        step(1, 4, 4, float(1))
        state["global_step"] = 1
        first, _ = store.commit(state, history, "fixture_attempt", 3)
        step(2, 3, 7, float(3))
        history.append(
            "epoch_events",
            {
                "epoch": 1,
                "global_step_end": 2,
                "updates": 2,
                "samples": 7,
                "lr_used": 1e-4,
                "pixel_loss_mean": 13 / 7,
                "fft_loss_raw_mean": 13 / 7,
                "fft_loss_weighted_mean": 1.3 / 7,
                "total_loss_mean": 14.3 / 7,
            },
        )
        state.update(global_step=2, completed_epochs=1, phase="TRAINING_COMPLETE")
        second, _ = store.commit(state, history, "fixture_attempt", 3)
        info, epoch_rows, _ = reconstruct(store.path)
        assert info["history_complete"] and len(epoch_rows) == 1
        assert epoch_rows[0]["pixel_loss_mean"] == pytest.approx(13 / 7)
        assert epoch_rows[0]["pixel_loss_mean"] != 2
        for snapshot in (first, second):
            write_json(
                store.path / "pointers/latest.json",
                {key: snapshot[key] for key in ("checkpoint_id", "manifest_sha256")},
            )
            plotted = plot_run(store.path)
            assert plotted["completed_epochs"] == int(snapshot is second)
        assert (store.path / "reports/curves/training_curve.svg").is_file()
        assert (store.path / "reports/curves/evaluation_history.csv").is_file()
        path = history.attempt / "train_steps.jsonl"
        path.write_bytes(path.read_bytes()[:-5])
        assert not reconstruct(store.path)[0]["history_complete"]
