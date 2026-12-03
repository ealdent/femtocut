"""Checks for prepare_data.py's handling of datasets whose bytes differ from the manifest."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("prepare_data", Path(__file__).with_name("prepare_data.py"))
assert spec is not None and spec.loader is not None
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

COMMITTED = json.loads((Path(__file__).with_name("datasets.json")).read_text())
NAMES = ["iris", "syn_n50_d10"]


class ManifestOutTests(unittest.TestCase):
    def run_prepare(self, altered, *extra):
        """Runs prepare_data on NAMES in a scratch tree whose manifest has a
        wrong hash for each dataset in `altered`."""
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = json.loads(json.dumps(COMMITTED))
        for name in altered:
            manifest["datasets"][name]["sha256"] = "0" * 64
        (tmp / "datasets.json").write_text(json.dumps(manifest))
        paths = dict(BENCH=tmp, DATA=tmp / "data", RAW=tmp / "data" / "raw", SPLITS=tmp / "splits")
        with patch.multiple(prep, **paths), patch.object(prep.sys, "argv", ["prepare_data.py", "--only", *NAMES, *extra]):
            prep.main()
        return tmp

    def test_synthetic_mismatch_gets_the_regenerated_hash(self):
        with tempfile.TemporaryDirectory() as out:
            target = Path(out) / "native.json"
            tmp = self.run_prepare(["syn_n50_d10"], "--manifest-out", str(target))
            written = json.loads(target.read_text())
            digest = hashlib.sha256((tmp / "data" / "syn_n50_d10.svm").read_bytes()).hexdigest()
            self.assertEqual(written["datasets"]["syn_n50_d10"]["sha256"], digest)
            self.assertEqual(written["regenerated_synthetic"], ["syn_n50_d10"])
            self.assertEqual(written["datasets"]["iris"]["sha256"], COMMITTED["datasets"]["iris"]["sha256"])
            # The scratch copy of the committed manifest is left alone.
            self.assertEqual(json.loads((tmp / "datasets.json").read_text())["datasets"]["syn_n50_d10"]["sha256"],
                             "0" * 64)

    def test_real_mismatch_is_refused_and_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as out:
            target = Path(out) / "native.json"
            with self.assertRaisesRegex(SystemExit, "real data differs.*iris"):
                self.run_prepare(["iris", "syn_n50_d10"], "--manifest-out", str(target))
            self.assertFalse(target.exists())

    def test_default_mode_still_fails_on_a_synthetic_mismatch(self):
        with self.assertRaisesRegex(SystemExit, "differs from the pinned manifest for: syn_n50_d10"):
            self.run_prepare(["syn_n50_d10"])


if __name__ == "__main__":
    unittest.main()
