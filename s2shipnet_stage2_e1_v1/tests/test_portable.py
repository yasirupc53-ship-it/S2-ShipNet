"""Portable tests run without PyTorch, CUDA or Ultralytics."""
import ast
import re
import unittest
from ..scripts.common import PACKAGE, ENCODER_SHA, CHECKPOINT_SHA, E0_SHA, js, source_digest

class PortableTest(unittest.TestCase):
    def test_sources_parse(self):
        for p in PACKAGE.rglob("*.py"):
            ast.parse(p.read_text(),filename=str(p))
    def test_hashes(self):
        for h in (ENCODER_SHA,CHECKPOINT_SHA,E0_SHA,source_digest()):
            self.assertRegex(h,r"^[0-9a-f]{64}$")
    def test_pilot_protocol(self):
        c=js(PACKAGE/"configs/pilot.json")
        self.assertEqual((c["epochs"],c["imgsz"],c["batch"],c["seed"],c["save_period"]),(5,1024,4,42,1))
        self.assertEqual(c["optimizer"],"AdamW")
        self.assertEqual(c["lr0"],0.001)
        self.assertTrue(c["amp"] and c["deterministic"])
        self.assertFalse(c["exist_ok"])

if __name__=="__main__":unittest.main()
