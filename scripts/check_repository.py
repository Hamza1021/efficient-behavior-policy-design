"""Verify preserved thesis artifacts without importing numerical dependencies or unpickling.

Use --prepare to materialize the frozen baseline kernel from its small ZIP.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "market_execution_runtime"
MANIFEST = ROOT / "docs" / "embedded_bundle_manifest.json"

def sha_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()

def sha_file(path):
    with path.open("rb") as stream:
        return sha_stream(stream)

def get_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))

def verify_bundle(runtime=RUNTIME):
    """Check every original embedded file, including the compressed checkpoint."""
    runtime = Path(runtime)
    manifest = get_manifest()
    checkpoint = manifest["checkpoint"]
    for name, expected in manifest["runtime_file_sha256"].items():
        if name == checkpoint["path"]:
            with zipfile.ZipFile(runtime / checkpoint["archive"]) as archive:
                assert archive.namelist() == [Path(name).name], "Unexpected checkpoint archive contents"
                with archive.open(Path(name).name) as stream:
                    actual = sha_stream(stream)
            local = runtime / name
            if local.exists() and sha_file(local) != expected:
                raise ValueError(f"Unpacked checkpoint differs: {name}")
        else:
            actual = sha_file(runtime / name)
        if actual != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")
    return len(manifest["runtime_file_sha256"])

def prepare_checkpoint(runtime=RUNTIME):
    """Restore the exact original pickle bytes; do not deserialize it here."""
    runtime = Path(runtime)
    info = get_manifest()["checkpoint"]
    dest = runtime / info["path"]
    if dest.exists():
        if sha_file(dest) != info["sha256"]:
            raise ValueError(f"Refusing to overwrite a different checkpoint: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pkl.tmp")
    try:
        with zipfile.ZipFile(runtime / info["archive"]) as archive:
            if archive.namelist() != [dest.name]:
                raise ValueError("Unexpected archive contents")
            with archive.open(dest.name) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
        if sha_file(tmp) != info["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest

def verify_models(runtime=RUNTIME):
    """Load only the verified thesis checkpoint and compare all four model hashes."""
    import sys
    import numpy as np
    runtime = Path(runtime)
    verify_bundle(runtime)
    prepare_checkpoint(runtime)
    sys.path.insert(0, str(runtime.resolve()))
    from engine import load_models
    models = load_models()
    manifest = json.loads((runtime / "manifest.json").read_text())
    if {m.name for m in models} != set(manifest["model_hashes"]):
        raise ValueError("Unexpected set of frozen models")
    for model in models:
        h = hashlib.sha256()
        for array in (model.pi, model.P, model.Rmean, model.R2, model.Rnext, model.initial):
            h.update(np.ascontiguousarray(array).tobytes())
        if h.hexdigest() != manifest["model_hashes"][model.name]:
            raise ValueError(f"Frozen model mismatch: {model.name}")
    return models

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Unpack the verified baseline checkpoint")
    parser.add_argument("--models", action="store_true", help="Also deserialize and verify all frozen models (requires numerical dependencies)")
    args = parser.parse_args()
    print(f"Verified {verify_bundle()} original embedded artifacts (source, tables, figures, calibration and checkpoint).")
    if args.prepare or args.models:
        print("Baseline checkpoint:", prepare_checkpoint())
    if args.models:
        print("Verified model hashes:", ", ".join(model.name for model in verify_models()))

if __name__ == "__main__":
    main()
