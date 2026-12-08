"""Create a portable, checksummed inference-only ZIP without workspace environments."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]

VERIFY_SCRIPT = '''"""Verify every packaged file using only Python's standard library."""
import hashlib
import json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "package_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing or invalid bundle path: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Bundle checksum mismatch: " + name)
    print("PASS:", len(manifest["files"]), "packaged files match SHA-256.")

if __name__ == "__main__":
    main()
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    registry_path = ROOT / "demo" / "artifacts" / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if digest(registry_path) != registry_path.with_suffix(".sha256").read_text(encoding="utf-8").strip():
        raise ValueError("Demo registry checksum mismatch")
    sources = {"README.md": ROOT / "demo" / "README.md", "run_demo.ps1": ROOT / "run_demo.ps1", "RUN_DEMO.bat": ROOT / "RUN_DEMO.bat",
               ".streamlit/config.toml": ROOT / ".streamlit" / "config.toml"}
    for name in ["__init__.py", "app.py", "styles.css", "inference.py", "reporting.py", "policy.py", "batch.py", "requirements.txt", "README.md"]:
        sources[f"demo/{name}"] = ROOT / "demo" / name
    for p in (ROOT / "demo" / "artifacts").rglob("*"):
        if p.is_file():
            sources[p.relative_to(ROOT).as_posix()] = p
    for name in [
        "__init__.py", "compat.py", "config.py", "io.py", "data.py", "decision.py",
        "metrics.py", "models.py", "ordinal.py", "stage_features.py",
        "balancing/__init__.py", "balancing/estimators.py",
    ]:
        sources[f"src/fedmml_triage/{name}"] = ROOT / "src" / "fedmml_triage" / name
    for name in ["RESULTS.md", "BALANCING_RESULTS.md", "EXPERIMENT_PROTOCOL.md", "TECHNICAL_SPECIFICATION.md"]:
        if (ROOT / "docs" / name).is_file():
            sources[f"docs/{name}"] = ROOT / "docs" / name
    for item in registry["models"].values():
        if digest(ROOT / "demo" / "artifacts" / item["file"]) != item["sha256"]:
            raise ValueError("Model checksum mismatch before packaging")
    hashes = {name: digest(source) for name, source in sorted(sources.items())}
    hashes["verify_bundle.py"] = hashlib.sha256(VERIFY_SCRIPT.encode()).hexdigest()
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:10]
    release_name = f"FedMML_Demo_{release_id}"
    target = ROOT / "dist" / release_name
    target.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    (target / "verify_bundle.py").write_text(VERIFY_SCRIPT, encoding="utf-8", newline="\n")
    manifest = {"schema_version": 1, "release_id": release_id, "name": release_name,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "default_model": registry["selected_model"], "provenance": registry["provenance"],
                "runtime_versions": registry["runtime_versions"], "files": hashes}
    (target / "package_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, expected in hashes.items():
        if digest(target / name) != expected:
            raise ValueError("Bundle copy changed file: " + name)
    zip_path = ROOT / "dist" / f"{release_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in [*sorted(hashes), "package_manifest.json"]:
            archive.write(target / name, f"{release_name}/{name}")
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(f"{release_name}/{name}")).hexdigest() != expected:
                raise ValueError("ZIP checksum mismatch: " + name)
    receipt = {"release_id": release_id, "directory": target.relative_to(ROOT).as_posix(),
               "zip": zip_path.relative_to(ROOT).as_posix(), "zip_sha256": digest(zip_path),
               "size_mb": round(zip_path.stat().st_size / 1048576, 2), "files": len(hashes)}
    (ROOT / "dist" / "latest_demo.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
