"""One job's process: ``python -m ftbench.worker <run folder>``.

The governor starts it with thread limits already in its environment. Exit codes:
0 done, 3 stopped on request (progress saved), 1 failed. The run folder says the same.
"""

import sys
import traceback
from pathlib import Path

from ftbench import stopping
from ftbench.runner import execute_run
from ftbench.runs import RunFolder
from ftbench.settings import get_settings

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_STOPPED = 3


def main(folder_path: str) -> int:
    stopping.install_handler()
    try:
        execute_run(RunFolder(Path(folder_path)), get_settings())
    except stopping.StopRequestedError:
        return EXIT_STOPPED
    except Exception:
        traceback.print_exc()
        return EXIT_FAILED
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
