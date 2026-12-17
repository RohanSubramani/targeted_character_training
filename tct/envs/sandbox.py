"""Run untrusted model-written Python in a subprocess.

This is a *research* sandbox: a fresh interpreter in a temp directory with a wall-clock
timeout and POSIX resource limits. It stops accidental damage and runaway loops. It is not
a security boundary against a determined adversary, so for large runs put the whole worker
in a container without network access (see docs/RUNBOOK.md) or swap in another
``CodeRunner`` (the interface is one method).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Protocol


@dataclass
class RunResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


class CodeRunner(Protocol):
    def run(self, script: str) -> RunResult: ...


def _limit_resources(memory_mb: int, cpu_seconds: int):
    def apply() -> None:  # runs in the child just before exec
        import resource

        mem = memory_mb * 1024 * 1024
        for limit, value in (
            (resource.RLIMIT_AS, (mem, mem)),
            (resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds)),
            (resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024)),
            (resource.RLIMIT_NPROC, (64, 64)),
        ):
            try:
                resource.setrlimit(limit, value)
            except (ValueError, OSError):
                pass
        os.setsid()

    return apply


@dataclass
class SubprocessRunner:
    timeout_seconds: float = 10.0
    memory_mb: int = 1024
    max_output_chars: int = 20_000

    def run(self, script: str) -> RunResult:
        with tempfile.TemporaryDirectory(prefix="tct_sandbox_") as workdir:
            path = os.path.join(workdir, "submission.py")
            with open(path, "w") as f:
                f.write(script)
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "HOME": workdir}
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", path],
                    cwd=workdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    preexec_fn=_limit_resources(self.memory_mb, int(self.timeout_seconds) + 1)
                    if os.name == "posix"
                    else None,
                )
            except subprocess.TimeoutExpired as e:
                out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
                return RunResult(exit_code=-9, stdout=out[: self.max_output_chars], stderr="timeout", timed_out=True)
            return RunResult(
                exit_code=proc.returncode,
                stdout=proc.stdout[: self.max_output_chars],
                stderr=proc.stderr[: self.max_output_chars],
                timed_out=False,
            )
