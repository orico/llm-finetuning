"""The README's plain-English methods table names exactly the methods of the main experiment."""

import re
from pathlib import Path

from ftbench.config import load_experiment

ROOT = Path(__file__).resolve().parents[2]
HELPER_KINDS = {"quantize", "teacher-labels"}
"""Jobs that prepare inputs for a method rather than being one."""


def test_every_method_job_has_a_readme_row_and_every_row_a_job() -> None:
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## The methods, in plain English")[1].split("\n## ")[0]
    in_readme = set(re.findall(r"job `([a-z0-9-]+)`", section))
    in_experiment = {
        spec.name
        for spec in load_experiment(ROOT / "configs" / "experiments" / "main.yaml")
        if spec.kind not in HELPER_KINDS
    }

    assert in_readme == in_experiment
    assert len(in_experiment) == 15
