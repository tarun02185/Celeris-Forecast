"""Portable, provisional saved-run packages; no fitting or model activation."""

from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .pipeline import validate_run, validate_saved_contract
from .storage import file_hash, resolve_run


FORMAT = "celeris-provisional-run-package-v1"
EVIDENCE_FORMAT = "celeris-provisional-run-package-v2"
PLANNING_FORMAT = "celeris-provisional-run-package-v3"
POINT_FORMAT = "celeris-frozen-point-package-v4"
CONTRACT_FILES = {"test_key.parquet", "forecast.parquet", "dim_sku.parquet", "submission.csv"}
REQUIRED_SOURCE = {"README.md", "pyproject.toml", "uv.lock", "src/celeris/cli.py",
                   "ui/package.json", "ui/package-lock.json"}
SOURCE_ROOT_FILES = {".gitignore", ".python-version", "AGENTS.md", "README.md", "pyproject.toml", "uv.lock"}
EXCLUDED_PARTS = {"docs", "outputs", ".git", ".venv", "node_modules", "dist", "__pycache__"}
LIMITATIONS = [
    "Provisional saved-run checkpoint, not a final release or champion promotion.",
    "Final policy freeze, locked evaluation/refit and full Gate C/D acceptance remain open.",
    "Joint-path procurement, event effects and macro-sensitive inference remain unavailable.",
    "The packaged source revision is serving code, not necessarily the original run's fitting code.",
    "Separate evidence bundles, planning SQLite jobs, inputs, local docs and environments are excluded.",
    "Existing run artifacts can contain supplied data and raw evidence; this is not a redacted package.",
    "Hashes verify integrity and internal consistency, not publisher authenticity.",
]
EVIDENCE_LIMITATIONS = [item for item in LIMITATIONS if not item.startswith('Separate evidence bundles,')] + [
    'Only explicitly selected evidence and its declared dependencies are included; inputs, local docs and environments are excluded.',
    'Evidence packaging verifies byte integrity and source/dependency lineage, not statistical validity or current serving-policy compatibility.',
    'Planning SQLite jobs and browser-local drafts are excluded.',
]
PLANNING_LIMITATIONS = EVIDENCE_LIMITATIONS[:-1] + [
    'Only selected completed scenario jobs and their terminal retry ancestors are included as a structured snapshot; restoration rebuilds a new SQLite database.',
    'Unselected jobs, live queues, worker locks and browser-local drafts are excluded. Procurement reviews retain their blocked status.',
]
POINT_LIMITATIONS = [
    'Frozen point policy, one-time holdout and as-of refit are complete; this is not a complete Gate C/D release.',
    'Production P90 procurement, event effects, launch/cannibalization effects and B2 uncertainty remain blocked.',
    'B2 has no macro response. B1 intervals and rejected joint paths cannot transfer to B2. DishTS remains excluded.',
    'The embedded final evidence archive preserves the exact pre-truth predictions, fitting snapshot, policy and access receipt.',
    'Only explicitly selected additional evidence/planning records are included. Inputs, local docs and environments are excluded.',
    'The package-local pointer selects this saved run; the original workspace pointer is unchanged.',
    'Serving source can be newer than the frozen evaluation/refit source; both revisions remain explicit.',
    'Hashes verify integrity and internal consistency, not publisher authenticity.',
]
GUIDE = """Celeris provisional saved-run package

This is a portable checkpoint, not a final release. Read package_manifest.json
for the exact source revision, original run provenance and remaining limitations.
No model is trained, selected, promoted or evaluated by packaging/restoration.
The bundle-local outputs/active_run.json selects the explicitly packaged run;
the original workspace pointer is never changed.

After restoring to a NEW directory, run from that directory (Python 3.12, uv):
  uv sync --frozen
  uv run celeris validate
For the UI (Node.js 24 or later):
  npm --prefix ui ci
  npm --prefix ui run build
  uv run celeris serve --ui ui/dist --port 8000
Open http://127.0.0.1:8000/overview. The API binds to loopback only.

Inputs are not included. Do not rerun the pipeline to view this saved run.
Separate anomaly/interval/event/scenario/procurement bundles are not included;
their unavailable states are expected. No build or environment is bundled.
Dependency installation may need network access unless caches are populated.
Do not treat restoration as a fresh-environment rehearsal or full Gate D pass.
"""


def _json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _safe_name(name):
    """Portable file names only, including Windows device/ADS restrictions."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Unsafe package path")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or path.as_posix() != name:
        raise ValueError("Unsafe package path")
    for part in path.parts:
        stem = part.split(".")[0].upper()
        if (part in {".", ".."} or part.endswith((".", " "))
                or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
                or stem in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                            *(f"LPT{i}" for i in range(1, 10))}):
            raise ValueError("Unsafe package path")
    return name


def _source_allowed(name):
    path = PurePosixPath(name)
    return (not EXCLUDED_PARTS.intersection(path.parts)
            and (name in SOURCE_ROOT_FILES or path.parts[0] in {"src", "tests", "config", "ui"})
            and path.suffix.lower() not in {".zip", ".pdf", ".pyc"}
            and not any(part.startswith(".env") for part in path.parts))


def _source_snapshot(source, *, exclude_planning=False, runtime_only=False):
    source = Path(source).resolve()
    command = ["git", "-c", f"safe.directory={source.as_posix()}", "-C", str(source)]

    def git(*args):
        return subprocess.run(command + list(args), check=True, capture_output=True).stdout

    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != source:
        raise ValueError("Source must be the repository root")
    if git("status", "--porcelain", "--untracked-files=normal").strip():
        raise ValueError("Commit source changes before packaging; source tree must be clean")
    commit = git("rev-parse", "HEAD").decode().strip()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit))) as archive:
        for entry in archive:
            if entry.isdir():
                continue
            name = _safe_name(entry.name)
            if exclude_planning and name in {"EXPERIMENTS.md", "UI-UX-PLAN.md", "UI-UX-AUDIT.md"}:
                continue
            if runtime_only and (name.startswith(("tests/", "ui/tests/"))
                                 or name in {"AGENTS.md", ".gitignore", "ui/playwright.config.ts"}):
                continue
            if not entry.isfile() or not _source_allowed(name):
                raise ValueError(f"Unsupported tracked source entry: {name}")
            files[name] = archive.extractfile(entry).read()
    if not REQUIRED_SOURCE.issubset(files):
        raise ValueError("Source snapshot lacks required application/lock files")
    return commit, files


def _artifact_files(manifest):
    files = {}
    kinds = set()
    for item in manifest["artifacts"]:
        name = _safe_name(item["relative_path"])
        if "/" in name or name == "manifest.json" or name.casefold() in files or item["artifact_kind"] in kinds:
            raise ValueError("Invalid or duplicate run artifact registration")
        files[name.casefold()] = item
        kinds.add(item["artifact_kind"])
    if not CONTRACT_FILES.issubset({item["relative_path"] for item in files.values()}):
        raise ValueError("Run manifest lacks registered submission contract files")
    return list(files.values())


def package_run(output, destination, source, run_id=None, evidence=()):
    """Publish a new ZIP after verifying it; refuse existing destinations."""
    path, manifest = resolve_run(output, run_id)
    artifacts = _artifact_files(manifest)
    result = validate_run(output, manifest["run_id"])
    point = manifest.get('checkpoint') == 'frozen_point_refit'
    if point:
        from .final_evidence import load_final_evidence
        load_final_evidence(path, manifest)
    commit, files = _source_snapshot(source)
    from .release_evidence import collect_evidence, PLANNING_KINDS, BUNDLE_IDS
    bundles, evidence_files = collect_evidence(output, manifest, evidence)
    planning = any(b['kind'] in PLANNING_KINDS for b in bundles)
    scenario_ids = [b['id'] for b in bundles if b['kind'] == 'scenarios']
    from .release_planning import SNAPSHOT_NAME, snapshot_jobs
    snapshot = snapshot_jobs(output, scenario_ids) if scenario_ids else None
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if destination.is_relative_to(Path(output).resolve() / "runs"):
        raise ValueError("Packages cannot be written inside immutable runs")
    if any(destination.is_relative_to(Path(output).resolve() / kind) for kind in BUNDLE_IDS):
        raise ValueError('Packages cannot be written inside immutable evidence collections')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    run_prefix = f"outputs/runs/{manifest['run_id']}"
    manifest_hash = file_hash(path / "manifest.json")
    entries = {}
    try:
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            def add(name, data):
                archive.writestr(name, data)
                entries[name] = {"sha256": sha256(data).hexdigest(), "byte_size": len(data)}

            for name, data in sorted(files.items()):
                add(name, data)
            guide = GUIDE if not bundles else GUIDE.replace(
                'Separate anomaly/interval/event/scenario/procurement bundles are not included;\n'
                'their unavailable states are expected.',
                'Selected evidence and required dependencies are listed in package_manifest.json.\n'
                'Unselected evidence and planning jobs are unavailable. Evidence retains its original\n'
                'decisions and limitations; inclusion does not authorize model or planning activation.')
            if planning:
                guide = guide.replace('Unselected evidence and planning jobs are unavailable.',
                    'Unselected evidence and planning jobs are unavailable. Selected completed scenarios\n'
                    'restore from planning_snapshot.json into a new planning.sqlite, with terminal retry\n'
                    'history preserved. No queued/running jobs or browser drafts are included.')
            if point:
                guide += ('\nThis is a completed frozen point-policy checkpoint, with advanced capabilities blocked.\n'
                          'The registered final_evidence.zip retains the one-time evaluation audit trail.\n'
                          'View the saved holdout in Forecast & Planning > Accuracy. Do not rerun it.\n')
            add("RESTORE.txt", guide.encode("utf-8"))
            add("outputs/active_run.json", _json_bytes({"run_id": manifest["run_id"], "manifest_sha256": manifest_hash}))
            for name in ["manifest.json"] + [item["relative_path"] for item in artifacts]:
                file = path / name
                if file.is_symlink() or file.resolve().parent != path.resolve():
                    raise ValueError("Run artifacts must be ordinary files inside the saved run")
                member = f"{run_prefix}/{name}"
                archive.write(file, member)
                entries[member] = {"sha256": file_hash(file), "byte_size": file.stat().st_size}
            for member, file in sorted(evidence_files.items()):
                archive.write(file, member)
                entries[member] = {"sha256": file_hash(file), "byte_size": file.stat().st_size}
            if snapshot is not None:
                add(SNAPSHOT_NAME, _json_bytes(snapshot))
            package = {"format": POINT_FORMAT if point else PLANNING_FORMAT if planning else EVIDENCE_FORMAT if bundles else FORMAT,
                       "created_at": datetime.now(timezone.utc).isoformat(),
                       "status": "provisional", "final_release": False, "source_commit": commit,
                       "source_files": sorted(files), "run_id": manifest["run_id"],
                       "run_manifest_sha256": manifest_hash, "input_archive_sha256": manifest["archive_sha256"],
                       "submission_rows": result["submission_rows"],
                       "limitations": POINT_LIMITATIONS if point else PLANNING_LIMITATIONS if planning else EVIDENCE_LIMITATIONS if bundles else LIMITATIONS,
                       "files": dict(sorted(entries.items()))}
            if bundles or point:
                package['evidence_bundles'] = bundles
            archive.writestr("package_manifest.json", _json_bytes(package))
        verify_package(temporary)
        # A hard link publishes without overwriting a concurrently created destination.
        destination.hardlink_to(temporary)
        return {"package_path": str(destination), "sha256": file_hash(destination),
                "run_id": manifest["run_id"], "source_commit": commit,
                "submission_rows": result["submission_rows"], "status": "provisional"}
    finally:
        temporary.unlink(missing_ok=True)


def _verify_open(archive):
    members = archive.infolist()
    names = [entry.filename for entry in members]
    normalized = [_safe_name(name).casefold() for name in names]
    if len(set(normalized)) != len(names):
        raise ValueError("Duplicate package members")
    for entry in members:
        if entry.orig_filename != entry.filename:
            raise ValueError("Unsafe package path normalization")
        mode = (entry.external_attr >> 16) & 0xFFFF
        if entry.is_dir() or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in {0, stat.S_IFREG}):
            raise ValueError("Package must contain ordinary files only")
    if "package_manifest.json" not in names:
        raise ValueError("Missing package manifest")
    package = json.loads(archive.read("package_manifest.json"))
    point = package.get('format') == POINT_FORMAT
    if point and (not isinstance(package.get('evidence_bundles'), list)
                  or any(not isinstance(b, dict) for b in package['evidence_bundles'])):
        raise ValueError('Missing frozen-point evidence inventory')
    planning = package.get('format') == PLANNING_FORMAT or (point and any(
        b.get('kind') in {'scenarios', 'procurement_reviews'} for b in package['evidence_bundles']))
    extended = package.get('format') in {EVIDENCE_FORMAT, PLANNING_FORMAT} or (point and bool(package['evidence_bundles']))
    if (package.get("format") not in {FORMAT, EVIDENCE_FORMAT, PLANNING_FORMAT, POINT_FORMAT} or package.get("status") != "provisional"
            or package.get("final_release") is not False
            or package.get("limitations") != (POINT_LIMITATIONS if point else PLANNING_LIMITATIONS if planning else EVIDENCE_LIMITATIONS if extended else LIMITATIONS)):
        raise ValueError("Unsupported package policy or final-release claim")
    if extended:
        if not isinstance(package.get('evidence_bundles'), list) or not package['evidence_bundles']:
            raise ValueError('Missing evidence bundle selection')
    elif 'evidence_bundles' in package and not point:
        raise ValueError('Legacy packages cannot declare evidence bundles')
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", package["run_id"]):
        raise ValueError("Invalid packaged run ID")
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", package["source_commit"]):
        raise ValueError("Invalid source revision")
    entries = package["files"]
    if set(names) != set(entries) | {"package_manifest.json"} or "package_manifest.json" in entries:
        raise ValueError("Package inventory mismatch")
    source_files = package["source_files"]
    if (len(set(source_files)) != len(source_files) or not REQUIRED_SOURCE.issubset(source_files)
            or not all(_source_allowed(_safe_name(name)) for name in source_files)):
        raise ValueError("Invalid packaged source inventory")
    for entry in members:
        if entry.filename == "package_manifest.json":
            continue
        expected = entries[entry.filename]
        digest = sha256()
        with archive.open(entry) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if entry.file_size != expected["byte_size"] or digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Package integrity failure: {entry.filename}")
    prefix = f"outputs/runs/{package['run_id']}"
    run_name = f"{prefix}/manifest.json"
    manifest = json.loads(archive.read(run_name))
    if manifest["run_id"] != package["run_id"] or manifest["status"] != "complete":
        raise ValueError("Packaged run is incomplete or mismatched")
    if point != (manifest.get('checkpoint') == 'frozen_point_refit'):
        raise ValueError('Frozen point runs require the explicit v4 package policy')
    artifacts = _artifact_files(manifest)
    expected_names = set(source_files) | {"RESTORE.txt", "outputs/active_run.json", run_name}
    expected_names.update(f"{prefix}/{item['relative_path']}" for item in artifacts)
    if extended:
        from .release_evidence import verify_evidence, PLANNING_KINDS
        expected_names.update(verify_evidence(package['evidence_bundles'], manifest,
            package['run_manifest_sha256'], entries, archive.read))
        if any(b['kind'] in PLANNING_KINDS for b in package['evidence_bundles']) != planning:
            raise ValueError('Planning evidence requires the planning package format')
        selected = [b['id'] for b in package['evidence_bundles'] if b['kind'] == 'scenarios']
        if selected:
            from .release_planning import SNAPSHOT_NAME, verify_jobs
            expected_names.add(SNAPSHOT_NAME)
            verify_jobs(json.loads(archive.read(SNAPSHOT_NAME)), selected, package['run_id'], archive.read)
    if set(entries) != expected_names:
        raise ValueError("Unexpected or missing package payload")
    if (entries[run_name]["sha256"] != package["run_manifest_sha256"]
            or manifest["archive_sha256"] != package["input_archive_sha256"]):
        raise ValueError("Packaged run provenance mismatch")
    pointer = json.loads(archive.read("outputs/active_run.json"))
    if pointer != {"run_id": package["run_id"], "manifest_sha256": package["run_manifest_sha256"]}:
        raise ValueError("Packaged pointer mismatch")
    for item in artifacts:
        expected = entries[f"{prefix}/{item['relative_path']}"]
        if expected != {"sha256": item["sha256"], "byte_size": item["byte_size"]}:
            raise ValueError("Packaged artifact registration mismatch")
    # Legacy historical targets stay opaque. V4 additionally validates the already
    # completed final evidence; it never reconstructs truth or executes inference.
    with TemporaryDirectory(prefix="celeris-package-contract-") as temporary:
        contract_path = Path(temporary)
        for name in CONTRACT_FILES:
            (contract_path / name).write_bytes(archive.read(f"{prefix}/{name}"))
        result = validate_saved_contract(contract_path, manifest)
        if point:
            from .final_evidence import REQUIRED, load_final_evidence
            for item in artifacts:
                if item['artifact_kind'] in REQUIRED:
                    (contract_path / item['relative_path']).write_bytes(archive.read(f"{prefix}/{item['relative_path']}"))
            load_final_evidence(contract_path, manifest)
    if result["submission_rows"] != package["submission_rows"]:
        raise ValueError("Packaged submission row count mismatch")
    return package


def verify_package(package):
    with ZipFile(package) as archive:
        manifest = _verify_open(archive)
    return {"status": "valid", "package_status": "provisional", "final_release": False,
            "run_id": manifest["run_id"], "source_commit": manifest["source_commit"],
            "submission_rows": manifest["submission_rows"], "files": len(manifest["files"]),
            "evidence_bundles": manifest.get('evidence_bundles', [])}


def restore_package(package, destination):
    """Verify and restore only into a new directory, without touching an existing app."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    # Keep the same archive handle between verification and extraction.
    with ZipFile(package) as archive:
        manifest = _verify_open(archive)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".celeris-restore-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "workspace"
            stage.mkdir()
            for entry in archive.infolist():
                target = stage / entry.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink)
            from .release_planning import SNAPSHOT_NAME, restore_jobs
            if SNAPSHOT_NAME in manifest['files']:
                restore_jobs(json.loads(archive.read(SNAPSHOT_NAME)), stage / 'outputs')
            # mkdir is an atomic no-clobber reservation on Windows and POSIX.
            destination.mkdir(exist_ok=False)
            # A failed move leaves a visible partial restore; retry in a new directory.
            for child in stage.iterdir():
                child.rename(destination / child.name)
    return {"restored_path": str(destination), "run_id": manifest["run_id"], "status": "provisional"}
