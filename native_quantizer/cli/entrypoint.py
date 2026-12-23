"""Process exit codes, termination signals and cancellation for CLI invocation."""
import contextlib
import os
import signal
import sys

from native_quantizer import events
from native_quantizer.errors import QuantizerError, UsageError


class _Terminated(KeyboardInterrupt):
    """A termination signal, raised so that cleanup and journals run as for Ctrl-C."""

    def __init__(self, signum):
        super().__init__(signum)
        self.exit_code = 128 + signum


@contextlib.contextmanager
def _termination_as_exception():
    """Turn SIGTERM and SIGHUP into an exception while a command runs.

    By default both end the process at once, which skips the final journal save
    and leaves temporary folders behind. A signal that is ignored, as under
    nohup, or that the caller already handles stays as it is."""
    def terminate(signum, _frame):
        raise _Terminated(signum)
    replaced = []
    for name in ('SIGTERM', 'SIGHUP'):
        signum = getattr(signal, name, None)
        # ValueError: signals can only be set from the main thread.
        with contextlib.suppress(ValueError):
            if signum is not None and signal.getsignal(signum) == signal.SIG_DFL:
                signal.signal(signum, terminate)
                replaced.append(signum)
    try:
        yield
    finally:
        for signum in replaced:
            signal.signal(signum, signal.SIG_DFL)


def entrypoint(argv=None) -> int:
    with _termination_as_exception():
        return _run(argv)


def _run(argv) -> int:
    try:
        from native_quantizer.cli.commands import main
        code = main(argv)
        events.emit('completion', ok=code == 0, exit_code=code)
        return code
    except BrokenPipeError:
        # Avoid another exception when Python flushes stdout after a pipe closes.
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, sys.stdout.fileno())
        os.close(fd)
        return 141
    except UsageError as exc:
        events.emit('completion', ok=False, exit_code=2, error=str(exc))
        print(f'Error: {exc}', file=sys.stderr)
        return 2
    except (QuantizerError, OSError, ValueError) as exc:
        events.emit('completion', ok=False, exit_code=1, error=str(exc))
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except ModuleNotFoundError as exc:
        if exc.name not in {'torch', 'numpy', 'safetensors'}:
            raise
        print('comfyui_native_quantizer requires torch (>=2.1), safetensors and numpy. '
              f'Missing dependency: {exc.name}', file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError) as exc:
        code = getattr(exc, 'exit_code', 130)
        events.emit('completion', ok=False, exit_code=code, error='cancelled')
        print('Cancelled.', file=sys.stderr)
        return code
    except Exception as exc:
        # A defect or a backend failure: keep the traceback, but tell event readers.
        events.emit('completion', ok=False, exit_code=1, error=f'{type(exc).__name__}: {exc}')
        raise
