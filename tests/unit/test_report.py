from pathlib import Path

import yaml

from ftbench.report import build_report, latest_results, markdown
from ftbench.runs import RunFolder, RunState, atomic


def write_run(
    runs: Path, run_id: str, name: str, accuracy: float, state: RunState = RunState.DONE
) -> None:
    folder = RunFolder.create(runs, "main", run_id)
    atomic.write_yaml(
        folder.spec_file, {"experiment": "main", "name": name, "kind": "method", "params": {}}
    )
    atomic.write_json(folder.provenance_file, {})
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
    write_run(runs, "20261215T000000Z-zero-shot-dddd", "zero-shot", 0.01)

    rows = latest_results(runs, experiment(tmp_path))

    assert [(r.name, r.run_id) for r in rows] == [
        ("zero-shot", "20261215T000000Z-zero-shot-dddd"),
        ("lora", "20261215T020000Z-lora-bbbb"),
    ]
    assert rows[1].weights == "lora"


def test_table_shows_gain_beyond_noise_and_the_report_files_are_written(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_run(runs, "20261215T000000Z-zero-shot-dddd", "zero-shot", 0.01)
    write_run(runs, "20261215T020000Z-lora-bbbb", "lora", 0.70)

    table = markdown(latest_results(runs, experiment(tmp_path)))
    markdown_file, figure = build_report(runs, experiment(tmp_path), tmp_path / "reports")

    assert "+69.0 (beyond noise)" in table
    assert "1.400%" in table
    assert "| 1.0 MB |" in table, "only weight files count, not the tokenizer"
    assert markdown_file.read_text().startswith("# Results: main")
    assert figure.stat().st_size > 0
