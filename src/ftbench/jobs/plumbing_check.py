"""A job that exercises the plumbing (run folder, trackers, governor) without any model."""

import time

from ftbench import stopping
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.runs import atomic

CHECKPOINT_FILE = "plumbing-check.json"


class PlumbingCheckParams(JobParams):
    steps: int = 3
    seconds_per_step: float = 0.0
    fail: bool = False
    resource_class: ResourceClass = ResourceClass.CPU


@register
class PlumbingCheckJob(Job[PlumbingCheckParams]):
    """Logs made-up metrics step by step, saving progress after each step so a stopped
    or crashed run resumes where it left off. Used by tests and `ftbench selftest`."""

    kind = "plumbing-check"
    default_resource_class = ResourceClass.CPU
    params_model = PlumbingCheckParams

    @property
    def resource_class(self) -> ResourceClass:
        return self.params.resource_class

    def execute(self, context: JobContext) -> None:
        checkpoint = context.folder.checkpoints_dir / CHECKPOINT_FILE
        first = atomic.read_json(checkpoint)["next_step"] if checkpoint.exists() else 0
        context.tracker.log_params({"steps": self.params.steps})
        for step in range(first, self.params.steps):
            time.sleep(self.params.seconds_per_step)
            context.tracker.log_metrics({"loss": 1.0 / (step + 1)}, step=step)
            atomic.write_json(checkpoint, {"next_step": step + 1})
            stopping.raise_if_stop_requested()
        if self.params.fail:
            raise RuntimeError("plumbing-check asked to fail")
        atomic.write_json(context.folder.result_file, {"steps": self.params.steps})
