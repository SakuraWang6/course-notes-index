"""Isolated LibreOffice conversions shared by slide rendering and OCR."""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import suppress
from pathlib import Path

_MAC_BINARY = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
_lock = threading.Lock()
_failure: str | None = None


def _binary() -> str:
    if sys.platform == "darwin":
        try:
            check = ctypes.CDLL("/usr/lib/system/libsystem_sandbox.dylib").sandbox_check
            check.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
            check.restype = ctypes.c_int
            status = check(os.getpid(), None, 0)
        except (OSError, AttributeError) as exc:
            raise RuntimeError("Cannot verify the macOS sandbox. LibreOffice was not started.") from exc
        if status != 0:
            raise RuntimeError("LibreOffice requires an approved, unsandboxed macOS process.")
        if _MAC_BINARY.is_file():
            return str(_MAC_BINARY)
    executable = shutil.which("soffice")
    if not executable:
        raise RuntimeError("LibreOffice is required for this conversion. Install it before retrying.")
    return executable


def _run(command: list[str], timeout: int) -> None:
    process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.DEVNULL)
    try:
        code = process.wait(timeout=timeout)
    except BaseException:
        # Terminate the isolated group, including descendants of a shell wrapper.
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        process.wait()
        raise
    if code:
        raise RuntimeError(f"LibreOffice exited with status {code}.")


def convert(source: Path, destination: Path, *, timeout: int) -> Path:
    """Serialize only the office subprocess and stop queued launches after a failure."""
    global _failure
    with _lock:
        if _failure:
            raise RuntimeError(_failure)
        try:
            binary = _binary()
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix="office-") as directory:
                work = Path(directory).resolve()
                fmt = destination.suffix[1:].lower()
                _run([
                    binary, f"-env:UserInstallation={(work / 'profile').as_uri()}",
                    "--headless", "--convert-to", fmt, "--outdir", str(work), str(source.resolve()),
                ], timeout)
                result = work / f"{source.stem}.{fmt}"
                if not result.is_file() or not result.stat().st_size:
                    raise RuntimeError("LibreOffice did not produce a non-empty output file.")
                result.replace(destination)
                return destination
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            _failure = f"Stopped LibreOffice conversions after failure on {source.name}. {exc}"
            raise RuntimeError(_failure) from exc
