"""Start the pinned engine server with local cancellation control.

Extend the application factory before the engine starts.
The adapter uses the installed scheduler barrier to confirm abort processing.

Flow: Server entry point called → Environment prepared → Pinned engine version checked →
Application builder wrapped → Control attached → Engine server starts
"""
from importlib.metadata import version

from .serve import ensure_env


def main() -> None:
    """Check the engine version, attach control endpoints, and start the engine server.

    Flow: Environment prepared → Engine version checked → Original application builder stored →
    Wrapped builder installed → Engine server starts
    If engine version differs: Raise RuntimeError
    """
    ensure_env()
    if version("vllm") != "0.30.0":
        raise RuntimeError("control adapter requires vllm 0.30.0")
    from vllm.entrypoints.launchers.api_server import entry
    from runtimes.control import attach_control
    original = entry.build_app

    def build_app(*args, **kwargs):
        """Build the engine application and attach request cancellation control.

        Flow: Engine arguments supplied → Original application built → Local control attached →
        Application returned
        """
        return attach_control(original(*args, **kwargs), "vllm")

    entry.build_app = build_app
    entry.main()


if __name__ == "__main__":
    main()
