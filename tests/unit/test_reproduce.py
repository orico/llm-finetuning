from pathlib import Path

import pytest

from ftbench.config import JobSpec
from ftbench.governor.queue import Queue
from ftbench.reproduce import (
    CodeChangedError,
    compare_results,
    find_run,
    reproduce,
    reproduced,
    same_result_files,
)
from ftbench.runner import CodePolicy, resolve, run_job
from ftbench.runs import RunFolder, atomic
from ftbench.settings import Settings

ALLOW = CodePolicy(allow_dirty=True, allow_unmerged=True)


def result(accuracy: float, hellaswag: float) -> dict[str, object]:
    return {
        "scores": {"accuracy": accuracy, "accuracy_band": 0.03, "macro_f1": 0.5, "unreadable": 0},
        "forgetting": {"hellaswag": {"accuracy": hellaswag, "band": 0.04}},
        "seconds": {"answer": 100.0},
    }


def test_runs_within_their_noise_bands_count_as_reproduced() -> None:
    rows = compare_results(result(0.50, 0.30), result(0.52, 0.33))

    assert reproduced(rows)
    accuracy = next(r for r in rows if r.metric == "accuracy")
    assert accuracy.difference == pytest.approx(0.02)
    assert accuracy.band == pytest.approx((0.03**2 * 2) ** 0.5)


def test_a_difference_beyond_the_band_is_not_reproduced() -> None:
    assert not reproduced(compare_results(result(0.50, 0.30), result(0.60, 0.30)))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path, mlflow_port=9, mlflow_request_timeout_s=0.5)


def test_reproduce_queues_the_exact_spec_tagged_and_refuses_changed_code(
    settings: Settings, tmp_path: Path
) -> None:
    spec = JobSpec(experiment="t", name="a", kind="plumbing-check", params={"steps": 2})
    folder = run_job(spec, settings, ALLOW)
    queue = Queue(tmp_path / "queue.db")

    found = find_run(settings.runs_dir, folder.run_id)
    provenance = atomic.read_json(found.provenance_file)
    provenance["code"]["commit"] = "0" * 40
    atomic.write_json(found.provenance_file, provenance)

    with pytest.raises(CodeChangedError, match="commit"):
        reproduce(found, queue, allow_code_change=False)
    job_id, differences = reproduce(found, queue, allow_code_change=True)

    job = queue.get(job_id)
    assert job.spec == resolve(spec)
    assert job.tags["reproduces"] == folder.run_id
    assert [d.item for d in differences] == ["commit"]


def test_results_without_scores_compare_ignoring_when_and_where(tmp_path: Path) -> None:
    a, b = RunFolder(tmp_path / "a"), RunFolder(tmp_path / "b")
    for folder, where in ((a, "/x"), (b, "/y")):
        folder.path.mkdir()
        atomic.write_json(
            folder.result_file, {"files": {"f": 1}, "folder": where, "modified_at": where}
        )

    assert same_result_files(a, b)
