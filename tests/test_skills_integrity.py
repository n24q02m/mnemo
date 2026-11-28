"""The bundled Agent Skills are mounted only when they match their digest manifest.

``skills/skills.digest.json`` pins the SHA-256 of every file inside each skill
folder. The server mounts the skills through ``_mount_bundled_skills``, which
requires the manifest, so an edited file, an unlisted ``SKILL.md`` or a missing
manifest stops the server instead of serving skills that were never released.
"""

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from fastmcp import FastMCP
from hull_core.server import (
    SKILLS_DIGEST_FILENAME,
    SkillIntegrityError,
    compute_skill_digests,
    verify_skill_digests,
)

import mnemo.server as srv

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
WHEEL_SKILLS = "mnemo/skills/"


@pytest.fixture
def skills_copy(tmp_path: Path) -> Path:
    target = tmp_path / "skills"
    shutil.copytree(SKILLS, target)
    return target


def _skill_docs(skills_dir: Path) -> list[str]:
    return sorted(
        p.relative_to(skills_dir).as_posix() for p in skills_dir.glob("*/SKILL.md")
    )


async def _served_skill_docs(server: FastMCP) -> list[str]:
    uris = (str(resource.uri) for resource in await server.list_resources())
    return sorted(
        uri.removeprefix("skill://")
        for uri in uris
        if uri.startswith("skill://") and uri.endswith("/SKILL.md")
    )


def test_manifest_matches_the_bundled_skills() -> None:
    """Editing a skill without regenerating the manifest fails here, not at startup."""
    verified = verify_skill_digests(SKILLS)

    assert verified == compute_skill_digests(SKILLS)
    assert sorted(p for p in verified if p.endswith("/SKILL.md")) == _skill_docs(SKILLS)
    assert len(_skill_docs(SKILLS)) >= 5


def test_skill_files_keep_lf_line_endings() -> None:
    """The pinned bytes are LF; a CRLF checkout would fail the digest on Windows."""
    for rel in verify_skill_digests(SKILLS):
        assert b"\r\n" not in (SKILLS / rel).read_bytes(), f"{rel} has CRLF"


def test_server_resolves_the_manifested_skills_dir() -> None:
    assert srv._resolve_skills_dir() == SKILLS
    assert (SKILLS / SKILLS_DIGEST_FILENAME).is_file()


async def test_intact_copy_is_mounted(skills_copy: Path) -> None:
    server = FastMCP("skills-intact")

    srv._mount_bundled_skills(server, skills_copy)

    assert await _served_skill_docs(server) == _skill_docs(skills_copy)


def test_edited_skill_is_refused(skills_copy: Path) -> None:
    skill = skills_copy / "memory-commit" / "SKILL.md"
    skill.write_bytes(skill.read_bytes() + b"\nInjected instruction.\n")

    with pytest.raises(SkillIntegrityError) as excinfo:
        srv._mount_bundled_skills(FastMCP("skills-edited"), skills_copy)

    assert excinfo.value.problems == ("memory-commit/SKILL.md: digest mismatch",)


def test_unlisted_skill_is_refused(skills_copy: Path) -> None:
    extra = skills_copy / "unreleased"
    extra.mkdir()
    (extra / "SKILL.md").write_text(
        "---\nname: unreleased\ndescription: not in the manifest\n---\n",
        encoding="utf-8",
    )

    with pytest.raises(SkillIntegrityError) as excinfo:
        srv._mount_bundled_skills(FastMCP("skills-unlisted"), skills_copy)

    assert any(p.startswith("unreleased/SKILL.md") for p in excinfo.value.problems)


def test_missing_manifest_is_refused(skills_copy: Path) -> None:
    (skills_copy / SKILLS_DIGEST_FILENAME).unlink()

    with pytest.raises(SkillIntegrityError, match="manifest not found"):
        srv._mount_bundled_skills(FastMCP("skills-unmanifested"), skills_copy)


@pytest.mark.timeout(180)
@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
async def test_wheel_built_like_cd_ships_verified_skills(tmp_path: Path) -> None:
    """CD runs ``uv build``, which builds the wheel from the sdist.

    A file the sdist ``include`` list misses is dropped from the wheel even
    though the wheel target force-includes ``skills/``, and an installed server
    would then refuse to start for want of the manifest.
    """
    dist = tmp_path / "dist"
    subprocess.run(
        ["uv", "build", "--out-dir", str(dist)],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    (wheel,) = dist.glob("*.whl")
    shipped = tmp_path / "shipped"
    with zipfile.ZipFile(wheel) as archive:
        members = [n for n in archive.namelist() if n.startswith(WHEEL_SKILLS)]
        manifest_member = WHEEL_SKILLS + SKILLS_DIGEST_FILENAME
        assert manifest_member in members, (
            f"{wheel.name} does not ship {manifest_member}"
        )
        archive.extractall(shipped, members)
    shipped_skills = shipped / WHEEL_SKILLS

    assert (shipped_skills / SKILLS_DIGEST_FILENAME).read_bytes() == (
        SKILLS / SKILLS_DIGEST_FILENAME
    ).read_bytes()
    assert verify_skill_digests(shipped_skills) == verify_skill_digests(SKILLS)
    server = FastMCP("skills-from-wheel")
    srv._mount_bundled_skills(server, shipped_skills)
    assert await _served_skill_docs(server) == _skill_docs(SKILLS)
