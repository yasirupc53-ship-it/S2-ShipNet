"""Portable tests of manifest/path/normalization logic using temporary toy images only."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from ..scripts.data import MANIFEST, REPORT, REAL, SYN, read_pool, resolve_image, load_array, sha256


class DataContractTests(unittest.TestCase):
    def test_windows_rebase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = resolve_image(r"C:\PythonProjects\S2-ShipNet-Code\datasets\final_dataset_972_split\train\images\0.png", root)
            self.assertEqual(p, root / REAL / "0.png")
            with self.assertRaises(ValueError):
                resolve_image(r"C:\OtherProject\dataset\0.png", root)
            with self.assertRaises(ValueError):
                resolve_image("../outside.png", root)

    def test_pool_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for group, count, directory in [
                ("real", 676, root / REAL),
                ("pilot", 20, root / SYN / "pilot/images"),
                ("batch_908", 908, root / SYN / "batch_908/images")]:
                directory.mkdir(parents=True)
                for i in range(count):
                    j = len(rows)
                    p = directory / f"{i}.png"
                    im = Image.new("L", (2, 2))
                    im.putdata([j % 256, j // 256, 120, 255])
                    im.save(p)
                    rows.append(dict(source_type="real" if group == "real" else "synthetic",
                        source_split="train", label_used_for_stage1="NO",
                        synthetic_batch="" if group == "real" else group,
                        image_path=str(p), record_id=f"id{j}", sha256=sha256(p),
                        source_image="" if group == "real" else str(root / REAL / "0.png"),
                        width=2, height=2, mode="L"))
            (root / MANIFEST).parent.mkdir(parents=True)
            (root / REPORT).write_text(json.dumps(dict(status="PASSED", real_training_images=676,
                real_validation_images_excluded=149, real_test_images_excluded=147,
                synthetic_training_images=928, total_pretraining_images=1604,
                unique_hashes_across_all_real_partitions_and_synthetic=1900,
                labels_consumed_by_stage1=False, synthetic_sources_verified_under_train_images=True,
                source_datasets_modified=False)))
            def write_rows():
                with (root / MANIFEST).open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader(); writer.writerows(rows)
            write_rows()
            records = read_pool(root)
            self.assertEqual(len(records), 1604)
            x = load_array(records[0], 16)
            self.assertEqual(x.shape, (1, 16, 16))
            self.assertTrue(0 <= x.min() <= x.max() <= 1)
            rows[0]["source_split"] = "val"
            write_rows()
            with self.assertRaisesRegex(ValueError, "Non-training"):
                read_pool(root)
            rows[0]["source_split"] = "train"
            write_rows()
            (root / REAL / "0.png").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_pool(root)


if __name__ == "__main__":
    unittest.main()
