from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_project as audit

class AuditTest(unittest.TestCase):
    def test_dataset_inventory_and_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "Datasets"
            source = data / "HQ-MPSD" / "English"
            source.mkdir(parents=True)
            wav = source / "sample.wav"
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
                f.writeframes(b"\x00\x00" * 1600)
            label = source / "labels.csv"
            label.write_text("id,start,end,label\nsample,0.00,0.10,real\n")
            before = label.read_bytes()
            with zipfile.ZipFile(data / "Spanish.zip", "w") as z:
                z.writestr("Spanish/labels.json", '{"test":"annotation"}')
                z.writestr("Spanish/example.flac", b"fixture")
            lines = []
            audit.scan_dataset(data, lines)
            report = "\n".join(lines)
            self.assertIn("Total extracted audio files: 1", report)
            self.assertIn("16000 Hz, 1 ch, 0.100s", report)
            self.assertIn("sample,0.00,0.10,real", report)
            self.assertIn("ZIP ARCHIVE: Spanish.zip", report)
            self.assertIn('{"test":"annotation"}', report)
            self.assertEqual(before, label.read_bytes())
            self.assertTrue(wav.is_file())

    def test_bootstrap_preserves_existing_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            cfg = root / "configs" / "project.json"
            cfg.write_text("keep")
            audit.bootstrap(root)
            self.assertEqual(cfg.read_text(), "keep")
            self.assertTrue((root / "reports").is_dir())
            self.assertTrue((root / "scripts" / "audit_project.py").is_file())

    def test_missing_dataset(self):
        with TemporaryDirectory() as tmp:
            lines = []
            audit.scan_dataset(Path(tmp) / "missing", lines)
            self.assertIn("Datasets directory not found.", lines)

    def test_npy_header_read_only(self):
        hdr = b"{'descr': '|O', 'fortran_order': False, 'shape': (), }"
        data = b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr + b"dummy"
        self.assertIn("'shape': ()", audit.binary_preview(data, ".npy"))
        self.assertNotIn("dummy", audit.binary_preview(data, ".npy"))

if __name__ == "__main__":
    unittest.main()
