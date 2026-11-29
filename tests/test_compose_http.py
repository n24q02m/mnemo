"""docker-compose.http.yml must mount instance config where the server reads it.

The server dir in the image is resolved from the Dockerfile ``ENV`` block and
the compose ``environment:`` list, the same way the server resolves it
(HOME, N24Q02M_HOME, XDG, profiles). A config file mounted anywhere else is
silently ignored and the server falls back to the no-auth loopback defaults.

A volume created by an image older than v2.25.0 keeps its data in
``/data/.mnemo``. A bind mount inside the server dir makes Docker create that
dir, owned by root, before the server starts: the one-time legacy copy is then
skipped and the server cannot write there. A one-shot step that mounts only
the volume therefore has to resolve the same data root first.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path, PurePosixPath

import yaml
from hull_core.config.settings import load_settings

from mnemo import cli
from mnemo.runtime import mnemo_config_dir

REPO = Path(__file__).resolve().parent.parent

# Every variable that moves the server dir (hull data_dir + resolve_profile).
_DIR_VARS = (
    "HOME",
    "USERPROFILE",
    "N24Q02M_HOME",
    "N24Q02M_USE_XDG",
    "XDG_CONFIG_HOME",
    "APPDATA",
    "MNEMO_PROFILE",
    "HULL_PROFILE",
)


def _runtime_stage_env() -> dict[str, str]:
    """``ENV`` pairs of the final Dockerfile stage (the image that runs)."""
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    stage = re.split(r"^FROM\s", text, flags=re.MULTILINE)[-1]
    joined = re.sub(r"\\\r?\n", " ", stage)
    env: dict[str, str] = {}
    for line in joined.splitlines():
        match = re.match(r"\s*ENV\s+(.*)", line)
        if not match:
            continue
        body = match.group(1).strip()
        if "=" not in body.split()[0]:
            key, _, value = body.partition(" ")
            env[key] = value.strip().strip('"')
            continue
        for key, value in re.findall(r'(\w+)=("[^"]*"|\S+)', body):
            env[key] = value.strip('"')
    return env


def _compose() -> dict:
    return yaml.safe_load(
        (REPO / "docker-compose.http.yml").read_text(encoding="utf-8")
    )


def _compose_env(service: dict) -> dict[str, str]:
    raw = service.get("environment") or {}
    items = (
        raw.items()
        if isinstance(raw, dict)
        else (entry.partition("=")[::2] for entry in raw)
    )
    env: dict[str, str] = {}
    for key, value in items:
        value = "" if value is None else str(value)
        env[key] = re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", value)
    return env


def _server_dir_in_image(
    monkeypatch, tmp_path, service: str = "mnemo"
) -> PurePosixPath:
    """Where mnemo_config_dir() lands inside the container of ``service``.

    Absolute container paths are rebased under ``tmp_path`` so the real
    resolution code runs on the host, then mapped back to POSIX form.
    """
    env = {**_runtime_stage_env(), **_compose_env(_compose()["services"][service])}
    assert "HOME" in env, "Dockerfile no longer sets HOME"
    env.setdefault("USERPROFILE", env["HOME"])
    for var in _DIR_VARS:
        monkeypatch.delenv(var, raising=False)
    for var in _DIR_VARS:
        if var in env:
            value = env[var]
            if value.startswith("/"):
                value = str(tmp_path.joinpath(*PurePosixPath(value).parts[1:]))
            monkeypatch.setenv(var, value)
    relative = mnemo_config_dir().relative_to(tmp_path)
    return PurePosixPath("/", *relative.parts)


def _bind_mounts(service: dict) -> dict[str, str]:
    mounts: dict[str, str] = {}
    for volume in service.get("volumes", []):
        parts = volume.split(":")
        if len(parts) >= 2 and parts[0].startswith("./"):
            mounts[PurePosixPath(parts[1]).name] = parts[1]
    return mounts


def _commented_mounts() -> dict[str, str]:
    text = (REPO / "docker-compose.http.yml").read_text(encoding="utf-8")
    found = re.findall(r"#\s*-\s*\./mnemo-config/(\S+?):(\S+?):ro", text)
    return dict(found)


def _migrate_step_name() -> str:
    services = _compose()["services"]
    gates = services["mnemo"].get("depends_on") or {}
    steps = [
        name
        for name, cond in gates.items()
        if isinstance(cond, dict)
        and cond.get("condition") == "service_completed_successfully"
    ]
    assert steps, "mnemo must wait for a one-shot step that resolves the data root"
    return steps[0]


def _migrate_step() -> dict:
    return _compose()["services"][_migrate_step_name()]


def test_config_mount_targets_the_server_config_dir(monkeypatch, tmp_path):
    expected = _server_dir_in_image(monkeypatch, tmp_path) / "config.toml"
    assert _bind_mounts(_compose()["services"]["mnemo"])["config.toml"] == str(expected)


def test_users_mount_targets_the_server_users_file(monkeypatch, tmp_path):
    server_dir = _server_dir_in_image(monkeypatch, tmp_path)
    config_dir = tmp_path / "multi"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        '[server]\nauth = "multi"\n', encoding="utf-8"
    )
    users_file = load_settings(config_dir).server.users_file
    assert users_file is not None
    relative = users_file.relative_to(config_dir)
    expected = server_dir / PurePosixPath(*relative.parts)
    assert _commented_mounts()["users.toml"] == str(expected)


def test_migrate_step_runs_before_any_mount_creates_the_server_dir(
    monkeypatch, tmp_path
):
    server_dir = _server_dir_in_image(monkeypatch, tmp_path)
    step = _migrate_step()
    mnemo = _compose()["services"]["mnemo"]
    assert step.get("image") == mnemo.get("image")
    assert step.get("build") == mnemo.get("build")
    assert step.get("user") == mnemo.get("user"), (
        "the migrate step must copy as the user the server writes as"
    )
    targets = [PurePosixPath(v.split(":")[1]) for v in step.get("volumes", [])]
    assert targets, "the migrate step must mount the data volume"
    assert all(not target.is_relative_to(server_dir) for target in targets), (
        "a mount inside the server dir would pre-create it before the copy"
    )
    data_volumes = {v.split(":")[0] for v in mnemo["volumes"] if not v.startswith("./")}
    assert {v.split(":")[0] for v in step["volumes"]} == data_volumes


def test_migrate_step_resolves_the_server_dir(monkeypatch, tmp_path):
    server_dir = _server_dir_in_image(monkeypatch, tmp_path)
    step_dir = _server_dir_in_image(monkeypatch, tmp_path, _migrate_step_name())
    assert step_dir == server_dir, (
        "the migrate step must copy into the dir the server reads"
    )


def test_migrate_step_command_copies_a_legacy_store(monkeypatch, tmp_path):
    step = _migrate_step()
    command = [*step["entrypoint"], *step.get("command", [])]
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert scripts["project"]["scripts"][command[0]] == "mnemo.cli:main"

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    legacy = tmp_path / ".mnemo"
    legacy.mkdir()
    (legacy / "memories.db").write_bytes(b"legacy-store")

    assert cli.main(command[1:]) == 0
    migrated = tmp_path / ".n24q02m" / "mnemo" / "memories.db"
    assert migrated.read_bytes() == b"legacy-store"
    assert (legacy / "memories.db").is_file()
