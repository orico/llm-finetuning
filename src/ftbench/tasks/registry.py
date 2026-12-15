"""Task name -> task: the one place that knows which tasks exist."""

from collections.abc import Callable

from ftbench.settings import Settings
from ftbench.tasks.banking77 import Banking77
from ftbench.tasks.base import Task
from ftbench.tasks.sql_create_context import SqlCreateContext

DEFAULT_TASK = "banking77"

TASKS: dict[str, Callable[[Settings], Task]] = {
    Banking77.name: Banking77,
    SqlCreateContext.name: SqlCreateContext,
}


class UnknownTaskError(ValueError):
    """The experiment names a task that does not exist."""


def build_task(name: str, settings: Settings) -> Task:
    try:
        return TASKS[name](settings)
    except KeyError:
        raise UnknownTaskError(f"unknown task {name!r}; known: {sorted(TASKS)}") from None
