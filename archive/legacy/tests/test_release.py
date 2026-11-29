from hashlib import sha256
import json
import shutil
import stat
import subprocess
from zipfile import ZipFile, ZipInfo

from fastapi.testclient import TestClient
import pytest

from celeris.api import create_app
from celeris.pipeline import validate_run
from celeris.release import package_run, restore_package, verify_package, _source_snapshot, REQUIRED_SOURCE
from celeris.storage import file_hash
from test_pipeline_api import tiny_run


def git(root, *args):
    return subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root),
                           "-c", "user.name=Package Test Fixture", "-c", "user.email=fixture@example.invalid",
                           *args], check=True, capture_output=True).stdout


@pytest.fixture(scope="module")
def source_repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("package-source")
    for name in REQUIRED_SOURCE:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"fixture {name}\n", encoding="utf-8")
    (root / ".gitignore").write_text("docs/\noutputs/\n", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "private.txt").write_text("ignored local instructions", encoding="utf-8")
    git(root, "init")
    git(root, "add", ".")
    git(root, "commit", "-m", "Package fixture")
    return root


@pytest.fixture(scope="module")
def saved_package(tiny_run, source_repo, tmp_path_factory):
    root, run, _, _, _ = tiny_run
    destination = tmp_path_factory.mktemp("package") / "checkpoint.zip"
    before = {file: file_hash(file) for file in run.iterdir() if file.is_file()}
    pointer = (root / "outputs" / "active_run.json").read_bytes()
    result = package_run(root / "outputs", destination, source_repo, run.name)
    assert result["sha256"] == file_hash(destination)
    assert result["status"] == "provisional"
    assert before == {file: file_hash(file) for file in before}
    assert pointer == (root / "outputs" / "active_run.json").read_bytes()
    return destination


def test_package_round_trip_preserves_submission_and_serves_saved_run(saved_package, tiny_run, tmp_path):
    _, run, _, _, _ = tiny_run
    result = verify_package(saved_package)
    assert result["submission_rows"] == 19 and result["final_release"] is False
    destination = tmp_path / "restored"
    restore_package(saved_package, destination)
    assert validate_run(destination / "outputs")["submission_rows"] == 19
    restored_run = destination / "outputs" / "runs" / run.name
    assert (restored_run / "submission.csv").read_bytes() == (run / "submission.csv").read_bytes()
    for file in run.iterdir():
        assert file_hash(restored_run / file.name) == file_hash(file)
    assert not (destination / "docs").exists()
    assert not (destination / ".git").exists()
    with TestClient(create_app(destination / "outputs")) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/forecast").json()["total"] == 19
        assert client.get("/api/export/submission?region=Unknown").content == (run / "submission.csv").read_bytes()


def test_existing_destinations_are_never_overwritten(saved_package, tiny_run, source_repo, tmp_path):
    root, run, _, _, _ = tiny_run
    before = saved_package.read_bytes()
    with pytest.raises(FileExistsError):
        package_run(root / "outputs", saved_package, source_repo, run.name)
    assert saved_package.read_bytes() == before
    with pytest.raises(FileExistsError):
        restore_package(saved_package, tmp_path)
    with pytest.raises(ValueError, match="immutable runs"):
        package_run(root / "outputs", run / "new.zip", source_repo, run.name)
    assert not (run / "new.zip").exists()


@pytest.mark.parametrize("damage", ["tamper", "missing", "unexpected", "pointer", "claim", "contract", "registration"])
def test_package_rejects_damage_and_does_not_publish_restore(saved_package, tmp_path, damage):
    with ZipFile(saved_package) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    package = json.loads(files["package_manifest.json"])
    prefix = f"outputs/runs/{package['run_id']}"

    def rehash(name):
        package["files"][name] = {"sha256": sha256(files[name]).hexdigest(), "byte_size": len(files[name])}

    if damage == "tamper":
        files["README.md"] += b"tampered"
    elif damage == "missing":
        del files["uv.lock"]
    elif damage == "unexpected":
        files["outputs/unregistered.txt"] = b"unregistered"
        rehash("outputs/unregistered.txt")
    elif damage == "pointer":
        files["outputs/active_run.json"] = b'{"run_id": "other", "manifest_sha256": "bad"}'
        rehash("outputs/active_run.json")
    elif damage == "claim":
        package["final_release"] = True
    else:
        manifest_name = f"{prefix}/manifest.json"
        manifest = json.loads(files[manifest_name])
        if damage == "contract":
            name = f"{prefix}/submission.csv"
            lines = files[name].decode().splitlines()
            cells = lines[1].split(",")
            cells[-1] = str(int(cells[-1]) + 1)
            lines[1] = ",".join(cells)
            files[name] = ("\n".join(lines) + "\n").encode()
            rehash(name)
            for artifact in manifest["artifacts"]:
                if artifact["relative_path"] == "submission.csv":
                    artifact.update(package["files"][name])
        else:
            manifest["artifacts"] = [a for a in manifest["artifacts"] if a["relative_path"] != "submission.csv"]
        files[manifest_name] = json.dumps(manifest).encode()
        rehash(manifest_name)
        package["run_manifest_sha256"] = package["files"][manifest_name]["sha256"]
        files["outputs/active_run.json"] = json.dumps({"run_id": package["run_id"],
            "manifest_sha256": package["run_manifest_sha256"]}).encode()
        rehash("outputs/active_run.json")
    files["package_manifest.json"] = json.dumps(package).encode()
    broken = tmp_path / "broken.zip"
    with ZipFile(broken, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    destination = tmp_path / "restore"
    with pytest.raises(ValueError):
        restore_package(broken, destination)
    assert not destination.exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", "dir\\escape", "NUL.txt",
                                  "file:stream", "dir/../escape", "dir/./file", "dir/file.", "README.MD"])
def test_package_rejects_unsafe_or_case_colliding_members(saved_package, tmp_path, name):
    damaged = tmp_path / "unsafe.zip"
    shutil.copyfile(saved_package, damaged)
    with ZipFile(damaged, "a") as archive:
        entry = ZipInfo()
        entry.filename = name  # Bypass Windows ZipInfo path normalization for hostile input.
        archive.writestr(entry, b"untrusted")
    with pytest.raises(ValueError, match="Unsafe|Duplicate"):
        verify_package(damaged)


def test_package_rejects_symlinks(saved_package, tmp_path):
    damaged = tmp_path / "symlink.zip"
    shutil.copyfile(saved_package, damaged)
    entry = ZipInfo("link")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(damaged, "a") as archive:
        archive.writestr(entry, "../outside")
    with pytest.raises(ValueError, match="ordinary files"):
        verify_package(damaged)


def test_source_snapshot_is_committed_and_ignores_local_docs(source_repo, tmp_path):
    root = tmp_path / "source"
    shutil.copytree(source_repo, root)
    revision, files = _source_snapshot(root)
    assert revision == git(root, "rev-parse", "HEAD").decode().strip()
    assert "docs/private.txt" not in files
    (root / "README.md").write_text("uncommitted", encoding="utf-8")
    with pytest.raises(ValueError, match="clean"):
        _source_snapshot(root)


def test_failed_build_leaves_no_package_or_temporary_file(tiny_run, source_repo, tmp_path, monkeypatch):
    root, run, _, _, _ = tiny_run
    def fail(_):
        raise ValueError("verification failed")
    monkeypatch.setattr("celeris.release.verify_package", fail)
    with pytest.raises(ValueError, match="verification failed"):
        package_run(root / "outputs", tmp_path / "failed.zip", source_repo, run.name)
    assert list(tmp_path.iterdir()) == []
