"""A job that exercises the plumbing (run folder, trackers, status) without any model."""

from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.runs import atomic


class PlumbingCheckParams(JobParams):
    steps: int = 3
    fail: bool = False


@register
class PlumbingCheckJob(Job[PlumbingCheckParams]):
    """Logs a few made-up metrics and a result; used by tests and `ftbench selftest`."""

    kind = "plumbing-check"
    resource_class = ResourceClass.CPU
    params_model = PlumbingCheckParams

    def execute(self, context: JobContext) -> None:
        context.tracker.log_params({"steps": self.params.steps})
        for step in range(self.params.steps):
            context.tracker.log_metrics({"loss": 1.0 / (step + 1)}, step=step)
        if self.params.fail:
            raise RuntimeError("plumbing-check asked to fail")
        atomic.write_json(context.folder.result_file, {"steps": self.params.steps})
