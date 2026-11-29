"""docker-compose.http.yml must mount instance config where the server reads it.

The image sets ``HOME=/data`` and pre-creates the instance dir, so the
one-time copy from a legacy ``~/.mnemo/`` never runs inside the container:
a config file mounted anywhere else is silently ignored and the server falls
back to the no-auth loopback defaults.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import yaml

from mnemo.runtime import mnemo_config_dir

REPO = Path(__file__).resolve().parent.parent


def _image_home() -> PurePosixPath:
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"^\s*HOME=(\S+)", dockerfile, re.MULTILINE)
    assert match, "Dockerfile no longer sets HOME"
    return PurePosixPath(match.group(1))


def _server_dir_in_image(monkeypatch, tmp_path) -> PurePosixPath:
    """Where mnemo_config_dir() lands when HOME is the image's HOME."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    relative = mnemo_config_dir().relative_to(tmp_path)
    return _image_home() / PurePosixPath(*relative.parts)


def _compose_mounts() -> dict[str, str]:
    compose = yaml.safe_load(
        (REPO / "docker-compose.http.yml").read_text(encoding="utf-8")
    )
    mounts: dict[str, str] = {}
    for volume in compose["services"]["mnemo"]["volumes"]:
        parts = volume.split(":")
        if len(parts) >= 2 and parts[0].startswith("./"):
            mounts[PurePosixPath(parts[1]).name] = parts[1]
    return mounts


def _commented_mounts() -> dict[str, str]:
    text = (REPO / "docker-compose.http.yml").read_text(encoding="utf-8")
    found = re.findall(r"#\s*-\s*\./mnemo-config/(\S+?):(\S+?):ro", text)
    return dict(found)


def test_config_mount_targets_the_server_config_dir(monkeypatch, tmp_path):
    expected = _server_dir_in_image(monkeypatch, tmp_path) / "config.toml"
    assert _compose_mounts()["config.toml"] == str(expected)


def test_users_mount_targets_the_server_config_dir(monkeypatch, tmp_path):
    expected = _server_dir_in_image(monkeypatch, tmp_path) / "users.toml"
    assert _commented_mounts()["users.toml"] == str(expected)
