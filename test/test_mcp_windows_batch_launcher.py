"""A Windows MCP server whose command is a ``.cmd`` or ``.bat`` gets each argument as written.

CreateProcess runs a batch file through ``cmd.exe``, which reads the command line again, so
the quoting ``subprocess.list2cmdline`` writes does not hold there: an argument such as a
server URL holding ``&`` was cut at it, and ``%NAME%`` was expanded. The gateway's pooled
backend and the stub's fallback child now start a batch head on the line
``deploy.engine.aws_spawn_command`` writes, and every other head keeps its argv.
"""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kiro_crew import platform_compat_offloop_spawn
from kiro_crew.deploy import engine
from kiro_crew.mcp_gateway import backend, stub_fallback

_CMD = r"C:\Windows\System32\cmd.exe"
_NPX = r"C:\Program Files (x86)\nodejs\npx.cmd"
_ARGS = ["-y", "mcp-remote", "https://h/x?a=1&b=2", "%COMPUTERNAME%"]
_LINE = (
    r'"C:\Windows\System32\cmd.exe" /e:ON /v:OFF /d /s /c ""C:\Program Files (x86)\nodejs\npx.cmd"'
    r' -y mcp-remote "https://h/x?a=1&b=2" "%%cd:~,%COMPUTERNAME%%cd:~,%""'
)


def _as_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    # aws_spawn_command reads the deploy engine's own platform flag and cmd.exe lookup.
    monkeypatch.setattr(engine, "IS_WINDOWS", True)
    monkeypatch.setattr(engine, "trusted_system_bin", {"cmd": _CMD}.get)


def test_a_pooled_batch_head_starts_as_one_cmd_line_and_an_exe_keeps_its_argv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, Any, dict[str, Any]]] = []

    async def fake_line(command_line: str, **kwargs: Any) -> str:
        seen.append(("line", command_line, kwargs))
        return "proc"

    async def fake_exec(*argv: str, **kwargs: Any) -> str:
        seen.append(("exec", list(argv), kwargs))
        return "proc"

    _as_windows(monkeypatch)
    monkeypatch.setattr(platform_compat_offloop_spawn, "create_subprocess_command_line", fake_line)
    monkeypatch.setattr(backend.asyncio, "create_subprocess_exec", fake_exec)

    for head in (_NPX, r"C:\tools\server.exe"):
        asyncio.run(backend._spawn_backend_process([head, *_ARGS], sandboxed=False, limit=7))

    assert seen == [
        ("line", _LINE, {"limit": 7}),
        ("exec", [r"C:\tools\server.exe", *_ARGS], {"limit": 7}),
    ]


def test_the_stub_fallback_child_starts_a_batch_head_as_one_cmd_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned: list[Any] = []

    class _Started(Exception):
        pass

    def fake_popen(spawn: Any, **_kwargs: Any) -> None:
        spawned.append(spawn)
        raise _Started

    _as_windows(monkeypatch)
    monkeypatch.setattr(stub_fallback, "windows_child_resolution", lambda c, e: (_NPX, "given"))
    monkeypatch.setattr(stub_fallback, "windows_bind_children_to_self", lambda: None)
    monkeypatch.setattr(stub_fallback.subprocess, "Popen", fake_popen)

    with pytest.raises(_Started):
        stub_fallback._fallback_spawn_child(["npx", *_ARGS], {})
    monkeypatch.setattr(stub_fallback.platform_compat, "IS_WINDOWS", True)
    # The filtered child opens kiro-cli's pipe before it starts the server.
    monkeypatch.setattr(stub_fallback, "open", lambda *_a, **_k: io.BytesIO(), raising=False)
    with pytest.raises(_Started):
        stub_fallback._fallback_filtered_child(["npx", *_ARGS], {}, frozenset({"a"}))

    assert spawned == [_LINE, _LINE]


_WHOLE = ['a"&echo.MARKER"', "100%PATH%", "x^y|z<w>v", "!PATH!", "", "C:\\", "two words", "plain"]


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe runs the batch launcher")
def test_a_pooled_batch_launcher_receives_every_argument_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    printer = tmp_path / "print_argv.py"
    printer.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    monkeypatch.setenv("KC_TEST_BATCH_PYTHON", sys.executable)
    launcher = tmp_path / "server.cmd"
    # cmd.exe reads a batch in the code page, so its paths come from env and %~dp0.
    batch = '@echo off\r\n"%KC_TEST_BATCH_PYTHON%" "%~dp0print_argv.py" %*\r\n'
    launcher.write_text(batch, encoding="ascii")
    args = ["https://h/x?a=1&b=2", "%COMPUTERNAME%", *_WHOLE]

    async def run() -> tuple[bytes, bytes]:
        proc = await backend._spawn_backend_process(
            [str(launcher), *args],
            sandboxed=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            limit=2**16,
        )
        return await proc.communicate()

    out, err = asyncio.run(run())

    assert err == b""
    assert out.decode().splitlines() == [json.dumps(args)]
