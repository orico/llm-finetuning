"""The quantize job: make the 4-bit MLX copy of the pinned model that QLoRA trains on."""

from ftbench.data.sources import file_manifest
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.models import get_model, local_files, quantized_dir
from ftbench.runs import atomic
from ftbench.trainers.mlx_backend import quantize


class QuantizeParams(JobParams):
    model: str = "gemma270m"


@register
class QuantizeJob(Job[QuantizeParams]):
    """Converts once; an existing copy is kept and only listed."""

    kind = "quantize"
    default_resource_class = ResourceClass.GPU
    params_model = QuantizeParams

    def execute(self, context: JobContext) -> None:
        model = get_model(self.params.model)
        target = quantized_dir(model, context.settings)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            quantize(local_files(model, context.settings), target)
        atomic.write_json(
            context.folder.result_file, {"folder": str(target), "files": file_manifest(target)}
        )
