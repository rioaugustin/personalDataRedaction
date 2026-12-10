import json
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset

from pii_redaction.config import SplitConfig
from pii_redaction.data import write_splits


class SplitManifestTests(unittest.TestCase):
    def test_write_splits_serializes_record_ids_as_json_lists(self):
        record = {
            "record_id": "en:1",
            "language": "en",
            "text": "Email a@example.test",
            "redacted_text": "Email [EMAIL]",
            "spans": [],
        }
        splits = {
            name: Dataset.from_list([{**record, "record_id": f"{name}:1"}])
            for name in ("train", "validation", "test")
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            write_splits(splits, output_dir, SplitConfig())
            manifest = json.loads((output_dir / "manifest.json").read_text())

        self.assertEqual(
            manifest["record_ids"],
            {
                "train": ["train:1"],
                "validation": ["validation:1"],
                "test": ["test:1"],
            },
        )


if __name__ == "__main__":
    unittest.main()
