from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import duckdb


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


class RunWriter:
    def __init__(self, output, run_id):
        self.output = Path(output).resolve()
        self.run_id = run_id
        self.stage = self.output / ".staging" / run_id
        self.final = self.output / "runs" / run_id
        self.stage.mkdir(parents=True, exist_ok=False)
        self.artifacts = []

    def register(self, kind, path, row_count=None):
        self.artifacts.append({"artifact_kind": kind, "relative_path": path.name, "sha256": file_hash(path),
                               "row_count": row_count, "byte_size": path.stat().st_size, "schema_version": 1})

    def table(self, name, frame):
        frame = frame.copy()
        frame.insert(0, "run_id", self.run_id)
        path = self.stage / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        self.register(name, path, len(frame))

    def json(self, name, value):
        path = self.stage / f"{name}.json"
        write_json(path, value)
        self.register(name, path)

    def csv(self, name, frame):
        path = self.stage / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        self.register(name, path, len(frame))

    def catalog(self):
        path = self.stage / "analytics.duckdb"
        with duckdb.connect(str(path)) as connection:
            for artifact in self.artifacts:
                if not artifact["relative_path"].endswith(".parquet"):
                    continue
                name = artifact["artifact_kind"]
                if not re.fullmatch(r"[a-z_][a-z_0-9]*", name):
                    raise ValueError("Invalid internal table name")
                # Materialized tables stay valid after the staging directory is renamed.
                connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM read_parquet(?)',
                                   [str(self.stage / artifact["relative_path"])])
        self.register("analytics", path)

    def publish(self, manifest, activate=True):
        manifest["artifacts"] = self.artifacts
        write_json(self.stage / "manifest.json", manifest)
        self.final.parent.mkdir(parents=True, exist_ok=True)
        self.stage.rename(self.final)
        if activate:
            atomic_json(self.output / "active_run.json", {"run_id": self.run_id, "manifest_sha256": file_hash(self.final / "manifest.json")})


def resolve_run(output, run_id=None):
    output = Path(output).resolve()
    active = None
    if run_id is None:
        active = json.loads((output / "active_run.json").read_text(encoding="utf-8"))
        run_id = active["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    path = output / "runs" / run_id
    manifest_path = path / "manifest.json"
    if active and file_hash(manifest_path) != active["manifest_sha256"]:
        raise ValueError("Active manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["run_id"] != run_id:
        raise ValueError("Run is not complete")
    return path, manifest


def validate_artifacts(path, manifest):
    for artifact in manifest["artifacts"]:
        file = (path / artifact["relative_path"]).resolve()
        if file.parent != path.resolve() or not file.is_file() or file_hash(file) != artifact["sha256"]:
            raise ValueError(f"Artifact integrity failure: {artifact['artifact_kind']}")


@contextmanager
def read_catalog(output, run_id=None):
    path, manifest = resolve_run(output, run_id)
    connection = duckdb.connect(str(path / "analytics.duckdb"), read_only=True)
    try:
        yield connection, manifest
    finally:
        connection.close()
