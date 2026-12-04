"""Checks for CPU affinity reporting and the dataset manifest override."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("run_benchmarks", Path(__file__).with_name("run_benchmarks.py"))
assert spec is not None and spec.loader is not None
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class AffinityTests(unittest.TestCase):
    def test_affinity_is_none_without_os_support(self):
        with patch.object(harness, "os", SimpleNamespace()):
            self.assertIsNone(harness.cpu_affinity())

    def test_linux_affinity_is_sorted(self):
        with patch.object(harness, "os", SimpleNamespace(sched_getaffinity=lambda pid: {3, 1})):
            self.assertEqual(harness.cpu_affinity(), [1, 3])

    def test_cpu_request_without_pinning_api_fails_explicitly(self):
        with patch.object(harness, "os", SimpleNamespace()), patch.object(
            harness.sys, "argv", ["run_benchmarks.py", "--out", "unused", "--cpu", "3"]
        ):
            with self.assertRaises(SystemExit) as exc:
                harness.main()
            self.assertEqual(exc.exception.code, 2)


class ManifestTests(unittest.TestCase):
    def test_default_manifest_is_datasets_json(self):
        with patch.dict(os.environ, {}, clear=True):
            expected = json.loads((harness.dsets.BENCH / "datasets.json").read_text())["datasets"]
            self.assertEqual(harness.dsets.manifest(), expected)

    def test_manifest_override_still_checks_hashes(self):
        entries = harness.dsets.manifest()
        entries["iris"]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps({"datasets": entries}))
            # A stand-in data file, so the test needs no downloaded data.
            (Path(tmp) / "iris.svm").write_text("1 1:0.5\n")
            with patch.dict(os.environ, {"FEMTOCUT_DATASET_MANIFEST": str(path)}), patch.object(
                harness.dsets, "DATA", Path(tmp)
            ):
                self.assertEqual(harness.dsets.manifest()["iris"]["sha256"], "0" * 64)
                with self.assertRaisesRegex(SystemExit, "does not match the SHA-256"):
                    harness.dsets.load("iris")


if __name__ == "__main__":
    unittest.main()
