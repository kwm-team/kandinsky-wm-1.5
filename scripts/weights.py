"""Fetch and verify native Kandinsky WM 1.5 inference weights."""

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weight_bundles import MANIFEST, MODELS, inspect_bundle, read_manifest  # noqa: E402


def _install_bundle(source: Path, target: Path, files) -> None:
    """Install verified cached files without depending on cache symlinks."""
    for name in [*files, MANIFEST]:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            try:
                os.link((source / name).resolve(), temporary)
            except OSError:
                shutil.copyfile(source / name, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def fetch(repo_id: str, revision: str, output: Path, *, model: str | None = None) -> None:
    if not re.fullmatch("[0-9a-fA-F]{40}", revision):
        raise ValueError("Pass a full 40-character Hub commit to --revision")
    if model is not None and model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ValueError("Install the Hub extra with uv sync --extra hub") from exc
    if (
        model == "multireference"
        and repo_id == "kandinskylab/Kandinsky-WM-1.5-AV"
        and revision.lower() == "4d0011bb8650201985e51d39b2a1d75240ab37b5"
    ):
        # The pinned release predates the public rename; its Hub paths are immutable.
        prefix = "f2lf/"
        options = {"repo_id": repo_id, "revision": revision}
        snapshot = Path(snapshot_download(**options, allow_patterns=[f"{prefix}{MANIFEST}"]))
        manifest = read_manifest(snapshot / prefix)
        if manifest.model != model:
            raise ValueError(f"Expected {model} bundle, found {manifest.model}")
        snapshot = Path(snapshot_download(**options, allow_patterns=[f"{prefix}{name}" for name in manifest.files]))
        source = snapshot / prefix
        inspect_bundle(source, expected_model=model, verify=True)
        target = output / model
        _install_bundle(source, target, manifest.files)
        inspect_bundle(target, expected_model=model, verify=True)
        print(target.resolve())
        return
    options = {"repo_id": repo_id, "revision": revision, "local_dir": output}
    prefix = f"{model}/" if model is not None else ""
    target = output / model if model is not None else output
    snapshot_download(**options, allow_patterns=[f"{prefix}{MANIFEST}"])
    manifest = read_manifest(target)
    if model is not None and manifest.model != model:
        raise ValueError(f"Expected {model} bundle, found {manifest.model}")
    snapshot_download(**options, allow_patterns=[f"{prefix}{name}" for name in manifest.files])
    inspect_bundle(target, expected_model=manifest.model, verify=True)
    print(target.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="Check a local weight bundle")
    inspect.add_argument("weights", type=Path)
    inspect.add_argument("--model", choices=MODELS)
    inspect.add_argument("--verify", action="store_true", help="Read all payloads and verify their SHA-256")

    hub = commands.add_parser("fetch", help="Download and verify the files in a pinned Hub manifest")
    hub.add_argument("--repo-id", required=True)
    hub.add_argument("--revision", required=True)
    hub.add_argument("--model", choices=MODELS, help="Download this model subfolder from a shared repository")
    hub.add_argument("--output", type=Path, required=True, help="Local directory that receives the selected files")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            bundle = inspect_bundle(args.weights, expected_model=args.model, verify=args.verify)
            print(json.dumps({
                "model": bundle.model,
                "files": len(bundle.files),
                "bytes": sum(file.size for file in bundle.files.values()),
                "sha256_verified": args.verify,
            }, indent=2))
        else:
            fetch(args.repo_id, args.revision, args.output, model=args.model)
    except (OSError, ValueError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
