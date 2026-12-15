from pathlib import Path

from ftbench.trainers.trl_backend import TrainSettings, common_arguments


def settings(batch_size: int, gradient_accumulation: int) -> TrainSettings:
    return TrainSettings(
        epochs=2,
        learning_rate=2e-4,
        batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        max_length=320,
        answer_tokens=160,
        evaluations_per_epoch=2,
        seed=0,
    )


def test_smaller_passes_added_up_count_updates_like_one_full_batch(tmp_path: Path) -> None:
    whole = common_arguments(settings(8, 1), examples=1000, checkpoints=tmp_path)
    halves = common_arguments(settings(4, 2), examples=1000, checkpoints=tmp_path)

    assert (halves["per_device_train_batch_size"], halves["gradient_accumulation_steps"]) == (4, 2)
    for key in ("eval_steps", "save_steps", "warmup_steps"):
        assert halves[key] == whole[key], key
