"""Tasks: data, prompts, reading answers and deciding whether they are right."""

from ftbench.tasks.banking77 import Banking77
from ftbench.tasks.base import Example, Messages, ParsedAnswer, Task
from ftbench.tasks.registry import DEFAULT_TASK, TASKS, UnknownTaskError, build_task
from ftbench.tasks.sql_create_context import SqlCreateContext

__all__ = [
    "DEFAULT_TASK",
    "TASKS",
    "Banking77",
    "Example",
    "Messages",
    "ParsedAnswer",
    "SqlCreateContext",
    "Task",
    "UnknownTaskError",
    "build_task",
]
