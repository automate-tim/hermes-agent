"""Apple ``container`` execution environment for sandboxed command execution.

macOS-native sandboxing via Apple's first-party ``container`` runtime (1.0+,
macOS 26+, Apple Silicon). Each container is a lightweight VM with its own guest
kernel — a stronger host-isolation boundary than Docker's shared-kernel namespaces.

This backend mirrors :class:`~tools.environments.docker.DockerEnvironment` in shape
and configuration so the terminal_tool factory can construct it identically, but:

  * uses the ``container`` CLI instead of ``docker``;
  * replicates in-guest capability hardening (``--cap-drop``/``--cap-add`` ARE
    supported by ``container run``) while relying on the per-VM boundary for the
    host-protection flags Docker needs (``--security-opt``/``--pids-limit``/
    ``--tmpfs`` have no host-flag equivalent and are unnecessary against a separate
    guest kernel);
  * uses container *name* as identity (Apple ``container`` has no ``--label`` /
    ``--filter label=`` system) for reuse and reaping.

Status: initial implementation for local testing. Known v1 simplifications are
marked ``# V1:`` inline.
"""

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Optional

from tools.environments.base import BaseEnvironment, _popen_bash, get_sandbox_dir

logger = logging.getLogger(__name__)

# `container` ships at /usr/local/bin per Apple's signed installer / Homebrew.
_CONTAINER_SEARCH_PATHS = [
    "/usr/local/bin/container",
    "/opt/homebrew/bin/container",
]

_container_executable: Optional[str] = None  # resolved once, cached
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NAME_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


# ---------------------------------------------------------------------------
# Binary resolution & availability
# ---------------------------------------------------------------------------


def find_container() -> Optional[str]:
    """Locate the Apple ``container`` CLI binary.

    Resolution: ``HERMES_CONTAINER_BINARY`` override → ``container`` on PATH →
    well-known install locations. Returns absolute path or ``None``.
    """
    global _container_executable
    if _container_executable is not None:
        return _container_executable

    override = os.getenv("HERMES_CONTAINER_BINARY")
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        _container_executable = override
        logger.info("Using HERMES_CONTAINER_BINARY override: %s", override)
        return override

    found = shutil.which("container")
    if found:
        _container_executable = found
        return found

    for path in _CONTAINER_SEARCH_PATHS:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            _container_executable = path
            logger.info("Found container at non-PATH location: %s", path)
            return path

    return None


def _macos_major() -> int:
    """Return the macOS major version (e.g. 26), or 0 if undeterminable."""
    try:
        ver = platform.mac_ver()[0]  # e.g. "26.1"
        return int(ver.split(".")[0]) if ver else 0
    except Exception:
        return 0


def _ensure_container_available() -> None:
    """Preflight: platform, binary, and a running container system.

    Raises ``RuntimeError`` with an actionable message on any failure. Critically,
    this also covers the first-run "no default kernel" prompt: if the system is not
    started, we instruct the user to start it rather than blocking on an interactive
    prompt (which is what makes ``container system start`` *look* like a hang).
    """
    if sys.platform != "darwin":
        raise RuntimeError(
            "apple_container backend requires macOS. Use 'docker' or another "
            "backend on this platform."
        )
    if platform.machine() != "arm64":
        raise RuntimeError(
            "apple_container backend requires Apple Silicon (arm64)."
        )
    major = _macos_major()
    if major and major < 26:
        # 1.0 technically runs on 15 but container networking/commands are limited.
        logger.warning(
            "apple_container on macOS %s: container networking/commands are limited "
            "below macOS 26. Behavior may be degraded.", major,
        )

    exe = find_container()
    if not exe:
        raise RuntimeError(
            "Apple 'container' not found. Install with 'brew install container' "
            "(macOS 26+, Apple Silicon)."
        )

    # Is the system service up? `container system status` returns non-zero / errors
    # when it isn't. We do NOT auto-start it here: the first-ever start prompts to
    # install a kernel and would block. Tell the user to start it once.
    try:
        result = subprocess.run(
            [exe, "system", "status"],
            capture_output=True, text=True, timeout=10,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        raise RuntimeError(
            f"Apple 'container system status' failed ({e}). Try: "
            "'container system start' (first run installs a kernel — answer Y)."
        )
    if result.returncode != 0:
        raise RuntimeError(
            "Apple container system is not running. Start it once with "
            "'container system start' (first run installs a kernel — answer Y), "
            "then retry."
        )


# ---------------------------------------------------------------------------
# Validation helpers (mirrors docker.py)
# ---------------------------------------------------------------------------


def _normalize_forward_env_names(forward_env: list[str] | None) -> list[str]:
    out, seen = [], set()
    for item in forward_env or []:
        if not isinstance(item, str):
            continue
        key = item.strip()
        if not key or not _ENV_VAR_NAME_RE.match(key) or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _normalize_env_dict(env: dict | None) -> dict[str, str]:
    if not env or not isinstance(env, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in env.items():
        if not isinstance(key, str) or not _ENV_VAR_NAME_RE.match(key.strip()):
            continue
        key = key.strip()
        if not isinstance(value, str):
            if isinstance(value, (int, float, bool)):
                value = str(value)
            else:
                continue
        out[key] = value
    return out


def _sanitize_name(value: str) -> str:
    """Coerce *value* into a container-name-safe token."""
    if not isinstance(value, str) or not value:
        return "unknown"
    cleaned = _NAME_SAFE_RE.sub("_", value)
    return cleaned[:48] or "unknown"


def _get_active_profile_name() -> str:
    try:
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name() or "default"
    except Exception:
        return "default"


# ---------------------------------------------------------------------------
# Security args — see module docstring and the port spec §4.
# ---------------------------------------------------------------------------

# Replicated in-guest capability hardening (SUPPORTED by `container run`).
# Host-protection flags Docker uses (--security-opt/--pids-limit/--tmpfs) are
# intentionally omitted: the per-container VM boundary subsumes them.
_BASE_SECURITY_ARGS = [
    "--cap-drop", "ALL",
    "--cap-add", "DAC_OVERRIDE",   # in-guest root writes to bind-mounted host dirs
    "--cap-add", "CHOWN",          # package managers set file ownership
    "--cap-add", "FOWNER",
]
_PRIVDROP_CAP_ARGS = ["--cap-add", "SETUID", "--cap-add", "SETGID"]


def _build_security_args(run_as_host_user: bool) -> list[str]:
    args = list(_BASE_SECURITY_ARGS)
    if not run_as_host_user:
        args += list(_PRIVDROP_CAP_ARGS)
    return args


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class AppleContainerEnvironment(BaseEnvironment):
    """Apple ``container`` (VM-per-container) execution backend.

    Mirrors DockerEnvironment's constructor so the factory can swap it in. Identity
    is carried by container *name* (``hermes-<profile>-<task>``) because Apple
    ``container`` has no label/filter system.
    """

    def __init__(
        self,
        image: str,
        cwd: str = "/root",
        timeout: int = 60,
        cpu: float = 0,
        memory: int = 0,
        disk: int = 0,
        persistent_filesystem: bool = False,
        task_id: str = "default",
        volumes: list = None,
        forward_env: list[str] | None = None,
        env: dict | None = None,
        network: bool = True,
        host_cwd: str = None,
        auto_mount_cwd: bool = False,
        run_as_host_user: bool = False,
        extra_args: list = None,
        persist_across_processes: bool = True,
    ):
        if cwd == "~":
            cwd = "/root"
        super().__init__(cwd=cwd, timeout=timeout)
        self._persistent = persistent_filesystem
        self._task_id = task_id
        self._run_as_host_user = run_as_host_user
        self._forward_env = _normalize_forward_env_names(forward_env)
        self._env = _normalize_env_dict(env)
        self._container_id: Optional[str] = None
        self._workspace_dir: Optional[str] = None
        self._home_dir: Optional[str] = None
        self._image = image

        _ensure_container_available()
        self._exe = find_container()

        # Identity by name (no labels in Apple container).
        profile = _sanitize_name(_get_active_profile_name())
        self._container_name = f"hermes-{profile}-{_sanitize_name(task_id)}"

        # ---- resource args ----
        resource_args: list[str] = []
        if cpu and cpu > 0:
            resource_args += ["--cpus", str(max(1, int(cpu)))]
        if memory and memory > 0:
            resource_args += ["--memory", f"{memory}m"]
        # V1: per-container disk limits not supported on Apple container; skip
        # (Docker also skips disk on darwin — same precedent).
        if disk and disk > 0:
            logger.debug("apple_container: per-container disk limit not supported; ignoring disk=%s", disk)
        # V1: --network=none not yet mapped; Apple container networking model differs.
        if not network:
            logger.debug("apple_container: network=False not yet mapped; container will have default networking")

        # ---- mounts ----
        volume_args: list[str] = []
        workspace_explicitly_mounted = False
        for vol in (volumes or []):
            if not isinstance(vol, str) or ":" not in vol.strip():
                continue
            vol = vol.strip()
            volume_args += ["--volume", vol]
            if ":/workspace" in vol:
                workspace_explicitly_mounted = True

        host_cwd_abs = os.path.abspath(os.path.expanduser(host_cwd)) if host_cwd else ""
        bind_host_cwd = (
            auto_mount_cwd and bool(host_cwd_abs)
            and os.path.isdir(host_cwd_abs) and not workspace_explicitly_mounted
        )

        writable_args: list[str] = []
        if self._persistent:
            sandbox = get_sandbox_dir() / "apple-container" / _sanitize_name(task_id)
            self._home_dir = str(sandbox / "home")
            os.makedirs(self._home_dir, exist_ok=True)
            writable_args += ["--volume", f"{self._home_dir}:/root"]
            if not bind_host_cwd and not workspace_explicitly_mounted:
                self._workspace_dir = str(sandbox / "workspace")
                os.makedirs(self._workspace_dir, exist_ok=True)
                writable_args += ["--volume", f"{self._workspace_dir}:/workspace"]
        # V1: non-persistent mode relies on the guest's own ephemeral fs (the VM
        # is disposable) rather than host --tmpfs flags, which Apple container
        # doesn't expose. Good enough for testing; revisit for size limits.

        if bind_host_cwd:
            volume_args = ["--volume", f"{host_cwd_abs}:/workspace", *volume_args]

        # Credential / skills / cache mounts (read-only). Apple container: verify
        # `:ro` suffix; fall back to --mount form if needed (see _ro_volume).
        volume_args += self._collect_readonly_mounts()

        # ---- env ----
        env_args: list[str] = []
        for k in self._forward_env:
            if k in os.environ:
                env_args += ["--env", f"{k}={os.environ[k]}"]
        for k, v in self._env.items():
            env_args += ["--env", f"{k}={v}"]

        security_args = _build_security_args(run_as_host_user)
        user_args = []
        if run_as_host_user:
            spec = self._host_user_spec()
            if spec:
                user_args = ["--user", spec]

        self._all_run_args = [
            *security_args, *resource_args, *volume_args, *writable_args,
            *env_args, *user_args, *(extra_args or []),
        ]

        self._start_container()

    # ------------------------------------------------------------------

    @staticmethod
    def _host_user_spec() -> Optional[str]:
        gu, gg = getattr(os, "getuid", None), getattr(os, "getgid", None)
        if gu is None or gg is None:
            return None
        try:
            return f"{gu()}:{gg()}"
        except Exception:
            return None

    def _ro_volume(self, host: str, container: str) -> list[str]:
        """Read-only mount. Prefer ``:ro`` suffix; the --mount form is the
        documented fallback if a future container version rejects ``:ro``."""
        # V1: assume :ro works on --volume (verify on target). If not, switch to:
        #   ["--mount", f"source={host},target={container},readonly"]
        return ["--volume", f"{host}:{container}:ro"]

    def _collect_readonly_mounts(self) -> list[str]:
        out: list[str] = []
        try:
            from tools.credential_files import (
                get_credential_file_mounts,
                get_skills_directory_mount,
                get_cache_directory_mounts,
            )
            for m in get_credential_file_mounts():
                src = Path(m["host_path"])
                if src.is_file():
                    out += self._ro_volume(m["host_path"], m["container_path"])
            for m in get_skills_directory_mount():
                if Path(m["host_path"]).is_dir():
                    out += self._ro_volume(m["host_path"], m["container_path"])
            for m in get_cache_directory_mounts():
                if Path(m["host_path"]).exists():
                    out += self._ro_volume(m["host_path"], m["container_path"])
        except Exception as e:
            logger.debug("apple_container: readonly mount collection skipped: %s", e)
        return out

    # ------------------------------------------------------------------

    def _find_existing(self) -> Optional[str]:
        """Return the id of a reusable container with our name, or None.

        Apple container has no label filter; parse `container ls --all --format json`
        and match on name.
        """
        try:
            r = subprocess.run(
                [self._exe, "ls", "--all", "--format", "json"],
                capture_output=True, text=True, timeout=10,
                stdin=subprocess.DEVNULL, check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            logger.debug("apple_container ls failed: %s", e)
            return None
        if r.returncode != 0:
            return None
        try:
            entries = json.loads(r.stdout or "[]")
        except (ValueError, TypeError):
            return None
        for e in entries if isinstance(entries, list) else []:
            cfg = (e.get("configuration") or {})
            name = cfg.get("id") or cfg.get("hostname") or e.get("id")
            if name == self._container_name:
                # status may be nested; best-effort
                return self._container_name
        return None

    def _start_container(self) -> None:
        """Reuse a same-named container if present, else `container run -d` it."""
        existing = self._find_existing()
        if existing:
            # Ensure it's started (idempotent; ignore "already running").
            subprocess.run(
                [self._exe, "start", existing],
                capture_output=True, timeout=30, stdin=subprocess.DEVNULL, check=False,
            )
            self._container_id = existing
            logger.info("apple_container: reusing %s", existing)
            return

        # Long-lived sleeper so we can `exec` into it repeatedly (mirrors how the
        # Docker backend keeps a container alive for exec).
        cmd = [
            self._exe, "run", "--detach",
            "--name", self._container_name,
            *self._all_run_args,
            self._image,
            "sh", "-c", "while true; do sleep 3600; done",
        ]
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120,
                stdin=subprocess.DEVNULL, check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            raise RuntimeError(f"apple_container run failed: {e}")
        if r.returncode != 0:
            raise RuntimeError(
                f"apple_container run failed (exit {r.returncode}): {r.stderr.strip()}"
            )
        self._container_id = self._container_name
        logger.info("apple_container: started %s (image=%s)", self._container_name, self._image)

    # ------------------------------------------------------------------
    # Required interface
    # ------------------------------------------------------------------

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        """Run *cmd_string* inside the container via `container exec ... bash`."""
        if not self._container_id:
            raise RuntimeError("apple_container: no container available")
        bash_flag = "-lc" if login else "-c"
        cmd = [
            self._exe, "exec", "--interactive",
            self._container_id, "bash", bash_flag, cmd_string,
        ]
        return _popen_bash(cmd, stdin_data=stdin_data)

    def cleanup(self):
        """Stop+remove the container unless persisting across processes.

        V1: simple synchronous-ish teardown. Persistent mode leaves the container
        in place for reuse; non-persistent stops+removes it.
        """
        cid = self._container_id
        self._container_id = None
        if not cid:
            if not self._persistent:
                for d in (self._workspace_dir, self._home_dir):
                    if d:
                        shutil.rmtree(d, ignore_errors=True)
            return
        if self._persistent:
            # Leave it running for reuse (mirrors Docker persist contract).
            return
        for action in (["stop", cid], ["rm", cid]):
            try:
                subprocess.run(
                    [self._exe, *action],
                    capture_output=True, timeout=30,
                    stdin=subprocess.DEVNULL, check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as e:
                logger.warning("apple_container %s failed: %s", action[0], e)
        for d in (self._workspace_dir, self._home_dir):
            if d:
                shutil.rmtree(d, ignore_errors=True)
