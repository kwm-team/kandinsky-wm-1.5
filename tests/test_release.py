from contextlib import redirect_stdout
import hashlib
import fnmatch
from io import StringIO
import json
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.weights import fetch, main as weights_main
from weight_bundles import inspect_bundle, read_manifest


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.relpath = "transformer/model.safetensors"
        self.payload = b"weights"
        self.files = {
            self.relpath: {"bytes": len(self.payload), "sha256": hashlib.sha256(self.payload).hexdigest()},
        }
        self.asset = self.root / self.relpath
        self.asset.parent.mkdir()
        self.asset.write_bytes(self.payload)

    def manifest(self, *, model="base-av", files=None):
        (self.root / "bundle.json").write_text(json.dumps({
            "format_version": 1, "model": model, "files": self.files if files is None else files,
        }))

    def test_reads_and_verifies_bundle(self):
        self.manifest()
        bundle = inspect_bundle(self.root, verify=True)
        self.assertEqual(bundle.model, "base-av")
        self.assertEqual(set(bundle.files), {self.relpath})

    def test_rejects_same_size_corruption_with_hashes_enabled(self):
        self.manifest()
        self.asset.write_bytes(b"WEIGHTS")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect_bundle(self.root, verify=True)

    def test_detects_missing_file_without_hashes(self):
        self.manifest()
        self.asset.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            inspect_bundle(self.root)

    def test_rejects_unsafe_manifest_paths(self):
        entry = self.files[self.relpath]
        for path in ("/model.pt", "../model.pt", "dir/../model.pt", "dir//model.pt", "model?.pt"):
            with self.subTest(path=path):
                self.manifest(files={path: entry})
                with self.assertRaisesRegex(ValueError, "path"):
                    read_manifest(self.root)

    def test_rejects_reserved_manifest_path_as_payload(self):
        self.manifest(files={"bundle.json": self.files[self.relpath]})
        with self.assertRaisesRegex(ValueError, "path"):
            read_manifest(self.root)

    def test_rejects_wrong_model_bundle(self):
        self.manifest(model="ucpe")
        with self.assertRaisesRegex(ValueError, "Expected ar"):
            inspect_bundle(self.root, expected_model="ar")

    def test_example_bundle_names_follow_the_release_labels(self):
        for name in ("ar", "multireference"):
            self.manifest(model=name)
            self.assertEqual(inspect_bundle(self.root, expected_model=name).model, name)

    def test_existing_autoregressive_manifest_is_still_readable(self):
        self.manifest(model="piflow")
        self.assertEqual(inspect_bundle(self.root, expected_model="ar").model, "ar")

    def test_existing_multireference_manifest_uses_the_public_model_name(self):
        self.manifest(model="f2lf")
        bundle = inspect_bundle(self.root, expected_model="multireference", verify=True)
        self.assertEqual(bundle.model, "multireference")

    def legacy_multireference_hub(self, *, prefix="f2lf", model="f2lf"):
        self.manifest(model=model)
        source = self.root / prefix
        source.mkdir()
        (self.root / "bundle.json").rename(source / "bundle.json")
        self.asset.parent.rename(source / "transformer")
        files = [path for path in source.rglob("*") if path.is_file()]

        def download(**options):
            cache = Path(options.get("local_dir", self.root / "hub-cache"))
            for path in files:
                relative = path.relative_to(self.root).as_posix()
                if any(fnmatch.fnmatchcase(relative, pattern) for pattern in options["allow_patterns"]):
                    target = cache / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            return str(cache)

        return SimpleNamespace(snapshot_download=download)

    def test_multireference_fetch_installs_a_verified_canonical_directory_and_can_repeat(self):
        hub = self.legacy_multireference_hub()
        output = self.root / "weights"
        argv = ["fetch", "--repo-id", "kandinskylab/Kandinsky-WM-1.5-AV",
                "--revision", "4d0011bb8650201985e51d39b2a1d75240ab37b5",
                "--model", "multireference", "--output", str(output)]
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            self.assertEqual(weights_main(argv), 0)
            self.assertEqual(weights_main(argv), 0)
        target = output / "multireference"
        self.assertEqual((target / self.relpath).read_bytes(), self.payload)
        self.assertEqual(inspect_bundle(target, expected_model="multireference", verify=True).model, "multireference")
        self.assertFalse((output / "f2lf").exists())
        self.assertEqual(sorted(path.name for path in target.iterdir()), ["bundle.json", "transformer"])
        if (self.root / "hub-cache").exists():
            shutil.rmtree(self.root / "hub-cache")
        inspect_bundle(target, expected_model="multireference", verify=True)

    def test_multireference_fetch_rejects_corrupt_hub_payload_before_installing(self):
        hub = self.legacy_multireference_hub()
        (self.root / "f2lf" / self.relpath).write_bytes(b"WEIGHTS")
        output = self.root / "weights"
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch("kandinskylab/Kandinsky-WM-1.5-AV", "4d0011bb8650201985e51d39b2a1d75240ab37b5", output, model="multireference")
        self.assertFalse((output / "multireference").exists())

    def test_multireference_installed_files_do_not_share_writable_hub_data(self):
        hub = self.legacy_multireference_hub()
        output = self.root / "weights"
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch("kandinskylab/Kandinsky-WM-1.5-AV", "4d0011bb8650201985e51d39b2a1d75240ab37b5", output, model="multireference")
        target = output / "multireference"
        (target / self.relpath).write_bytes(b"changed")
        self.assertEqual((self.root / "f2lf" / self.relpath).read_bytes(), self.payload)
        cached = self.root / "hub-cache/f2lf" / self.relpath
        if cached.exists():
            self.assertEqual(cached.read_bytes(), self.payload)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch("kandinskylab/Kandinsky-WM-1.5-AV", "4d0011bb8650201985e51d39b2a1d75240ab37b5", output, model="multireference")
        self.assertEqual((target / self.relpath).read_bytes(), self.payload)

    def test_multireference_failed_publication_restores_a_working_installation(self):
        hub = self.legacy_multireference_hub()
        output = self.root / "weights"
        args = ("kandinskylab/Kandinsky-WM-1.5-AV", "4d0011bb8650201985e51d39b2a1d75240ab37b5", output)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch(*args, model="multireference")
        target = output / "multireference"
        old_manifest = (target / "bundle.json").read_bytes()
        source = self.root / "f2lf"
        (source / self.relpath).write_bytes(b"updated")
        document = json.loads((source / "bundle.json").read_text())
        document["files"][self.relpath]["sha256"] = hashlib.sha256(b"updated").hexdigest()
        (source / "bundle.json").write_text(json.dumps(document))
        import os
        rename, replace = os.rename, os.replace
        failed = [False]

        def fail_publication(a, b, *extra, **kwargs):
            if not failed[0] and Path(b) in (target, target / "bundle.json"):
                failed[0] = True
                raise OSError("injected publication failure")
            operation = replace if Path(b) == target / "bundle.json" else rename
            return operation(a, b, *extra, **kwargs)

        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            with patch("os.rename", side_effect=fail_publication), patch("os.replace", side_effect=fail_publication):
                with self.assertRaisesRegex(OSError, "injected publication failure"):
                    fetch(*args, model="multireference")
        self.assertTrue(failed[0])
        self.assertEqual((target / "bundle.json").read_bytes(), old_manifest)
        self.assertEqual((target / self.relpath).read_bytes(), self.payload)
        inspect_bundle(target, expected_model="multireference", verify=True)

    def test_multireference_corrupt_canonical_download_preserves_previous_installation(self):
        hub = self.legacy_multireference_hub(prefix="multireference", model="multireference")
        output = self.root / "weights"
        target = output / "multireference"
        shutil.copytree(self.root / "multireference", target)
        (self.root / "multireference" / self.relpath).write_bytes(b"WEIGHTS")
        manifest_path = self.root / "multireference/bundle.json"
        document = json.loads(manifest_path.read_text())
        document["files"][self.relpath]["sha256"] = hashlib.sha256(b"updated").hexdigest()
        manifest_path.write_text(json.dumps(document))
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch("example/new-release", "a" * 40, output, model="multireference")
        self.assertEqual((target / self.relpath).read_bytes(), self.payload)
        inspect_bundle(target, expected_model="multireference", verify=True)

    def test_multireference_fetch_reads_a_canonical_subfolder_in_new_releases(self):
        hub = self.legacy_multireference_hub(prefix="multireference", model="multireference")
        output = self.root / "weights"
        target = output / "multireference"
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch("example/new-release", "a" * 40, output, model="multireference")
        self.assertEqual(inspect_bundle(target, expected_model="multireference", verify=True).model, "multireference")

    def test_fetch_uses_the_same_pinned_revision_for_manifest_and_payload(self):
        self.manifest()
        revision = "a" * 40
        downloads = []

        def record_download(**options):
            downloads.append(options)

        hub = SimpleNamespace(snapshot_download=record_download)
        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch("example/base", revision, self.root)

        expected = {"repo_id": "example/base", "revision": revision, "local_dir": self.root}
        self.assertEqual(downloads, [
            {**expected, "allow_patterns": ["bundle.json"]},
            {**expected, "allow_patterns": [self.relpath]},
        ])

    def test_fetch_rejects_a_mutable_revision(self):
        with self.assertRaisesRegex(ValueError, "40-character"):
            fetch("example/base", "main", self.root)

    def test_fetch_downloads_one_bundle_from_a_shared_repo(self):
        self.manifest(model="ar")
        (self.root / "ar").mkdir()
        (self.root / "bundle.json").rename(self.root / "ar/bundle.json")
        self.asset.parent.rename(self.root / "ar/transformer")
        downloads = []
        hub = SimpleNamespace(snapshot_download=lambda **options: downloads.append(options))

        with patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(StringIO()):
            fetch("example/shared", "a" * 40, self.root, model="ar")

        common = {"repo_id": "example/shared", "revision": "a" * 40, "local_dir": self.root}
        self.assertEqual(downloads, [
            {**common, "allow_patterns": ["ar/bundle.json"]},
            {**common, "allow_patterns": [f"ar/{self.relpath}"]},
        ])


if __name__ == "__main__":
    unittest.main()
