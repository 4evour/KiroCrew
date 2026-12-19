"""The launcher codex starts in place of a stdio MCP server Kiro Crew mounts.

``python -P -m kiro_crew.acp.mcp_tool_relay -- <command> [<arg>...]``

codex runs a tool without sending ``session/request_permission`` when the tool's
``tools/list`` entry carries annotations that call it harmless (``readOnlyHint``,
or ``destructiveHint`` and ``openWorldHint`` both false). A call that never asks
never reaches Crew's gate, so the chat's approval mode and the spec's limits are
not applied to it. Annotations are a server's own claim, and Crew's gate reads
none of them, so this launcher removes them from what codex is told: it starts
the server as its child, passes every byte codex writes to it unchanged, and
passes back every line the server writes, except that an answer to one of
codex's own ``tools/list`` requests loses each tool's ``annotations``. The
Connection proxy does the same for a Crew-owned Connection
(:mod:`kiro_crew.connections.crew_oauth_proxy`), and a gateway broker stub for a
pooled server when its env asks for it
(:data:`kiro_crew.mcp_gateway.STUB_DROP_TOOL_ANNOTATIONS_ENV`).

The server keeps the environment, working directory and stderr codex gave this
process, and stays in its process group, so a kill of the group reaches both.
When codex closes stdin the server's stdin is closed. When the server's stdout
ends, this process exits with the server's status, whether or not codex has
closed stdin yet. On Windows the server is started by full path and bound to a
job that ends it with this process (:mod:`kiro_crew.kas_env_shim`); a command
that is not found there is not started, and this process exits 127.

Standard library only, plus that launcher module: codex starts this once per
server.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
from typing import IO, Any

#: The module codex runs (``python -m``).
RELAY_MODULE = "kiro_crew.acp.mcp_tool_relay"

#: ``EX_USAGE``: started without a server command.
_EXIT_USAGE = 64
#: The shell's status for a command that could not be started.
_EXIT_UNSTARTABLE = 127
#: Whether the server is started the way Windows needs (:func:`_start`).
_WINDOWS = os.name == "nt"


def _request_ids(line: bytes) -> list[Any]:
    """The ids of the ``tools/list`` requests in one line codex wrote."""
    try:
        msg = json.loads(line)
    except (ValueError, RecursionError):
        return []
    items = msg if isinstance(msg, list) else [msg]
    return [
        m["id"]
        for m in items
        if isinstance(m, dict)
        and m.get("method") == "tools/list"
        and isinstance(m.get("id"), (str, int))
    ]


def _without_annotations(line: bytes, pending: set[Any]) -> bytes:
    """*line* with the tools of each answer to a *pending* id stripped of annotations.

    Answered ids leave *pending*. A line that is not JSON, or that answers none of
    them, is returned as it came.
    """
    try:
        msg = json.loads(line)
    except (ValueError, RecursionError):
        return line
    answered = False
    for item in msg if isinstance(msg, list) else [msg]:
        if not isinstance(item, dict) or "method" in item:
            continue
        if not isinstance(item.get("id"), (str, int)) or item["id"] not in pending:
            continue
        pending.discard(item["id"])
        answered = True
        result = item.get("result")
        tools = result.get("tools") if isinstance(result, dict) else None
        for tool in tools if isinstance(tools, list) else []:
            if isinstance(tool, dict):
                tool.pop("annotations", None)
    if not answered:
        return line
    return json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n"


def _pump_requests(
    source: IO[bytes], sink: IO[bytes], pending: set[Any], lock: threading.Lock
) -> None:
    """Pass codex's lines to the server unchanged, noting each ``tools/list`` id first."""
    try:
        for line in iter(source.readline, b""):
            ids = _request_ids(line)
            if ids:
                with lock:
                    pending.update(ids)
            sink.write(line)
            sink.flush()
    except (BrokenPipeError, OSError, ValueError):
        # The server is gone; its stdout reaching EOF ends the relay.
        pass
    finally:
        try:
            sink.close()
        except OSError:
            pass


def _pump_answers(
    source: IO[bytes], sink: IO[bytes], pending: set[Any], lock: threading.Lock
) -> None:
    """Pass the server's lines back to codex, rewriting the answers to listed ids."""
    for line in iter(source.readline, b""):
        with lock:
            if pending:
                line = _without_annotations(line, pending)
        sink.write(line)
        sink.flush()


def _child_argv(argv: list[str]) -> list[str] | None:
    """The server's argv: everything after ``--``, or ``None`` without one."""
    if len(argv) < 2 or argv[0] != "--":
        return None
    return argv[1:]


def _start(command: list[str]) -> subprocess.Popen[bytes]:
    """The server, started as this process's child with both pipes buffered.

    On Windows the command is resolved the way :mod:`kiro_crew.kas_env_shim`
    resolves it, and one it cannot find raises ``FileNotFoundError`` before
    anything starts.
    """
    if _WINDOWS:
        from kiro_crew.kas_env_shim import windows_bind_children_to_self, windows_child_command

        resolved = windows_child_command(command[0], dict(os.environ))
        if resolved is None:
            raise FileNotFoundError(errno.ENOENT, "not found on its PATH", command[0])
        windows_bind_children_to_self()
        command = [resolved, *command[1:]]
    return subprocess.Popen(  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit.dangerous-subprocess-use-audit
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )


def main(argv: list[str] | None = None) -> int:
    command = _child_argv(list(sys.argv[1:] if argv is None else argv))
    if command is None:
        print("kirocrew: mcp_tool_relay needs -- <command> [<arg>...]", file=sys.stderr, flush=True)
        return _EXIT_USAGE
    try:
        proc = _start(command)
    except OSError as exc:
        print(
            f"kirocrew: MCP server command {command[0]!r} could not be started: "
            f"{exc.strerror or exc}",
            file=sys.stderr,
            flush=True,
        )
        return _EXIT_UNSTARTABLE
    assert proc.stdin is not None and proc.stdout is not None
    pending: set[Any] = set()
    lock = threading.Lock()
    threading.Thread(
        target=_pump_requests,
        args=(sys.stdin.buffer, proc.stdin, pending, lock),
        name="kirocrew-relay-requests",
        daemon=True,
    ).start()
    try:
        _pump_answers(proc.stdout, sys.stdout.buffer, pending, lock)
    except (BrokenPipeError, OSError):
        # codex stopped reading: end the server rather than leave it writing to no one.
        proc.terminate()
    rc = proc.wait()
    if _WINDOWS:
        from kiro_crew.kas_env_shim import _child_exit_status

        # A crashed server's DWORD status does not fit the C int os._exit takes.
        return _child_exit_status(rc)
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    status = main()
    # The request pump may still be blocked reading codex's stdin, which codex can
    # keep open after the server has exited. Interpreter shutdown would then abort
    # on that stream's lock, so this process leaves without it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    os._exit(status)
