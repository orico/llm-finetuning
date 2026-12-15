from pathlib import Path

import pandas as pd
import pytest
import yaml

from ftbench.report import (
    MixedTasksError,
    build_report,
    experiment_task,
    latest_results,
    markdown,
)
from ftbench.runs import REPRODUCES_TAG, RunFolder, RunState, atomic
from ftbench.tasks import ParsedAnswer

ANSWERS = 100


class OneIntentTask:
    """A task whose reader knows one intent, written two ways."""

    name = "one-intent"
    display_name = "One intent"
    has_label_list = True

    def parse(self, answer: str) -> ParsedAnswer:
        if answer.lower() == "right":
            return ParsedAnswer("right", "exact")
        return ParsedAnswer(None, "no intent name found")

    def is_right(self, parsed: ParsedAnswer, reference: str) -> bool:
        return parsed.label == reference


TASK = OneIntentTask()


def write_run(
    runs: Path,
    run_id: str,
    name: str,
    accuracy: float,
    state: RunState = RunState.DONE,
    tags: dict[str, str] | None = None,
) -> None:
    folder = RunFolder.create(runs, "main", run_id)
    atomic.write_yaml(
        folder.spec_file, {"experiment": "main", "name": name, "kind": "method", "params": {}}
    )
    atomic.write_json(folder.provenance_file, {"tags": tags or {}})
    right = round(accuracy * ANSWERS)
    pd.DataFrame(
        {
            "row_id": list(range(ANSWERS)),
            "label": ["right"] * ANSWERS,
            "answer": ["Right"] * right + ["wrong"] * (ANSWERS - right),
            "parsed_label": [None] * ANSWERS,  # as saved by an older reader that missed "Right"
            "parse_reason": ["no intent name found"] * ANSWERS,
            "correct": [False] * ANSWERS,
        }
    ).to_parquet(folder.predictions_file)
    folder.set_status(state)
    (folder.weights_dir / "adapter.safetensors").write_bytes(b"0" * 1_000_000)
    (folder.weights_dir / "tokenizer.json").write_bytes(b"0" * 5_000_000)
    atomic.write_json(
        folder.result_file,
        {
            "scores": {
                "accuracy": accuracy,
                "accuracy_band": 0.03,
                "macro_f1": 0.4,
                "unreadable": 2,
            },
            "forgetting": {q: {"accuracy": 0.5, "band": 0.04} for q in ("hellaswag", "piqa")},
            "training": {"trainable_share": 0.014, "weights_bytes": 48_000_000}
            if name != "zero-shot"
            else None,
            "seconds": {"train": 120.0},
        },
    )


def experiment(tmp_path: Path) -> Path:
    path = tmp_path / "main.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "experiment": "main",
                "defaults": {"kind": "method"},
                "jobs": [
                    {"name": "zero-shot", "params": {}},
                    {"name": "quantize", "kind": "quantize"},
                    {"name": "lora", "params": {"training": {"weights": "lora"}}},
                    {"name": "dora", "params": {"training": {"weights": "dora"}}},
                ],
            }
        )
    )
    return path


def test_newest_finished_run_of_each_method_in_file_order(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_run(runs, "20261215T010000Z-lora-aaaa", "lora", 0.5)
    write_run(runs, "20261215T020000Z-lora-bbbb", "lora", 0.7)
    write_run(runs, "20261215T030000Z-lora-cccc", "lora", 0.9, RunState.FAILED)
    write_run(runs, "20261215T040000Z-lora-eeee", "lora", 0.6, tags={REPRODUCES_TAG: "x"})
    write_run(runs, "20261215T000000Z-zero-shot-dddd", "zero-shot", 0.01)

    rows = latest_results(runs, experiment(tmp_path), TASK)  # type: ignore[arg-type]

    assert [(r.name, r.run_id) for r in rows] == [
        ("zero-shot", "20261215T000000Z-zero-shot-dddd"),
        ("lora", "20261215T020000Z-lora-bbbb"),
    ], "the failed run and the reproduce rerun are left out"
    assert rows[1].weights == "lora"


def test_scores_come_from_the_saved_answers_read_by_the_given_reader(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_run(runs, "20261215T020000Z-lora-bbbb", "lora", 0.7)

    (row,) = latest_results(runs, experiment(tmp_path), TASK)  # type: ignore[arg-type]

    assert row.accuracy == 0.7, "the saved reading marked every answer wrong"
    assert row.scores.unreadable == 30


def test_table_shows_gain_beyond_noise_and_the_report_files_are_written(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_run(runs, "20261215T000000Z-zero-shot-dddd", "zero-shot", 0.01)
    write_run(runs, "20261215T020000Z-lora-bbbb", "lora", 0.70)

    table = markdown(
        latest_results(runs, experiment(tmp_path), TASK),  # type: ignore[arg-type]
        TASK.display_name,
    )
    markdown_file, figure = build_report(runs, experiment(tmp_path), tmp_path / "reports", TASK)  # type: ignore[arg-type]

    assert "+69.0 (beyond noise)" in table
    assert "1.400%" in table
    assert "| 1.0 MB |" in table, "only weight files count, not the tokenizer"
    assert markdown_file.read_text().startswith("# Results: main")
    assert "## Which differences are real" in markdown_file.read_text()
    assert figure.stat().st_size > 0


def test_the_report_finds_the_task_its_methods_run_on(tmp_path: Path) -> None:
    path = experiment(tmp_path)
    assert experiment_task(path) == "banking77"

    raw = yaml.safe_load(path.read_text())
    raw["jobs"][2]["params"]["task"] = "sql"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(MixedTasksError):
        experiment_task(path)
