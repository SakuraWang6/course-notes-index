"""Exercise launcher decisions without starting LibreOffice or sending signals."""

import os
import signal
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import office_conversion as office


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(office, "_failure", None)
    monkeypatch.setattr(office.sys, "platform", "darwin")
    library = Mock()
    library.sandbox_check.return_value = 0
    monkeypatch.setattr(office.ctypes, "CDLL", Mock(return_value=library))
    binary = tmp_path / "soffice"
    binary.touch()
    monkeypatch.setattr(office, "_MAC_BINARY", binary)
    start = Mock()
    start.return_value.wait.return_value = 0
    monkeypatch.setattr(office.subprocess, "Popen", start)
    monkeypatch.setattr(office.os, "killpg", Mock(), raising=False)
    return start, library.sandbox_check


@pytest.mark.parametrize("status", [1, -1])
def test_unverified_or_sandboxed_process_never_launches(tmp_path, launcher, status):
    start, check = launcher
    check.return_value = status
    with pytest.raises(RuntimeError, match="unsandboxed"):
        office.convert(tmp_path / "image.emf", tmp_path / "image.png", timeout=1)
    check.assert_called_once_with(os.getpid(), None, 0)
    start.assert_not_called()


def test_private_profile_and_output(tmp_path, launcher):
    start, _ = launcher
    profiles = []

    def convert(command, **kwargs):
        assert command[0] == str(office._MAC_BINARY)
        assert kwargs["start_new_session"] is True
        work = Path(command[command.index("--outdir") + 1])
        assert command[1] == f"-env:UserInstallation={(work / 'profile').as_uri()}"
        profiles.append(work)
        (work / "deck.pdf").write_bytes(b"%PDF-test")
        return start.return_value

    start.side_effect = convert
    for _ in range(2):
        out = office.convert(tmp_path / "deck.pptx", tmp_path / "render out" / "deck.pdf", timeout=2)
        assert out.read_bytes() == b"%PDF-test"
    assert profiles[0] != profiles[1] and all(not p.exists() for p in profiles)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_timeout_cleans_group_and_blocks_future_launches(tmp_path, launcher):
    start, _ = launcher
    child = start.return_value
    child.pid = 9876
    child.wait.side_effect = [subprocess.TimeoutExpired("office", 1), 0]
    for _ in range(2):
        with pytest.raises(RuntimeError, match="timed out"):
            office.convert(tmp_path / "test.emf", tmp_path / "test.png", timeout=1)
    start.assert_called_once()
    office.os.killpg.assert_called_once_with(child.pid, signal.SIGKILL)
    assert child.wait.call_count == 2


@pytest.mark.parametrize("code", [-6, 0])
def test_crash_or_missing_output_stops_other_workers(tmp_path, launcher, code):
    start, _ = launcher
    start.return_value.wait.return_value = code
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Stopped LibreOffice"):
            office.convert(tmp_path / "deck.pptx", tmp_path / "deck.pdf", timeout=1)
    start.assert_called_once()
