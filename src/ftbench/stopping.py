"""A polite stop: SIGTERM asks the running job to save its progress and exit.

The worker installs the handler; long jobs call ``raise_if_stop_requested`` at
safe points (for example after a checkpoint), and training loops check
``stop_requested`` to save before leaving.
"""

import signal
from types import FrameType


class StopRequestedError(Exception):
    """The governor or a person asked this job to stop; its progress is saved."""


_requested = False


def _on_sigterm(signum: int, frame: FrameType | None) -> None:
    global _requested
    _requested = True


def install_handler() -> None:
    signal.signal(signal.SIGTERM, _on_sigterm)


def stop_requested() -> bool:
    return _requested


def raise_if_stop_requested() -> None:
    if _requested:
        raise StopRequestedError("stop requested")
