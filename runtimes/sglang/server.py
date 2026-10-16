"""Start the pinned engine server with local cancellation control.

Attach control endpoints before the server starts.
Confirm cancellation through the tokenizer manager request state.

Flow: Server entry point called → Environment prepared → Pinned engine version checked →
Control attached → Engine server starts → Child processes stop on exit
"""
from importlib.metadata import version
import os

from .serve import ensure_env


def main() -> None:
    """Check the engine version, attach control endpoints, and start the selected engine.

    Flow: Environment prepared → Engine version checked → Control attached → Server arguments
    read → Engine server starts
    If engine version differs: Raise RuntimeError
    On server exit: Stop child processes
    """
    ensure_env()
    if version("sglang") != "0.5.21":
        raise RuntimeError("control adapter requires sglang 0.5.21")
    import sys
    from sglang.launch_server import run_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.entrypoints.http_server import app
    from sglang.srt.utils import kill_process_tree
    from runtimes.control import attach_control
    attach_control(app, "sglang")
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
