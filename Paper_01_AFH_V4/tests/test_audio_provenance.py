"""Public LC3 preflight tests. No audio, native LC3 install or network required."""

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from v4_recovery.audio import lc3_provenance as provenance


class TestSourceArchive(unittest.TestCase):
    def test_pin_agrees_with_frozen_result(self):
        result = json.loads((ROOT / "v4_recovery/audio/audio_result.json").read_bytes())
        self.assertEqual(provenance.ARCHIVE_SHA256, result["archive_sha256"])

    def test_wrong_hash_stops_before_zip_parse(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "invalid.zip"
            source.write_bytes(b"wrong input")
            with self.assertRaisesRegex(ValueError, "Stage 22 archive SHA-256 mismatch"):
                with provenance.verified_archive(source):
                    self.fail("Unverified bytes reached the decoder")

    def test_validated_zip_can_be_read(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "valid.zip"
            with zipfile.ZipFile(source, "x") as archive:
                archive.writestr("example.txt", b"test")
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(provenance, "ARCHIVE_SHA256", expected):
                with provenance.verified_archive(source) as archive:
                    self.assertEqual(archive.read("example.txt"), b"test")


class TestDecoderBinary(unittest.TestCase):
    def test_actual_shared_object_lookup(self):
        # Exercise the platform loader without requiring the private codec.
        if os.name == "nt":
            module = ct.WinDLL("kernel32")
        else:
            module = SimpleNamespace(lc3_decode=ct.CDLL(None).getpid)
        path = provenance._decoder_path(module)
        self.assertTrue(path.is_absolute())
        self.assertTrue(path.is_file())
        proof = provenance.decoder_provenance(SimpleNamespace(_lib=module, sha256=None))
        self.assertEqual(proof["liblc3_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(proof["liblc3_filename"], path.resolve().name)

    def test_loaded_hash_must_match_configured_hash(self):
        with TemporaryDirectory() as tmp:
            binary = Path(tmp).resolve() / "library.dll"
            binary.write_bytes(b"simulated bytes")
            expected = hashlib.sha256(binary.read_bytes()).hexdigest()
            codec = SimpleNamespace(_lib=object(), sha256=expected)
            with patch.object(provenance, "_decoder_path", return_value=binary):
                self.assertEqual(provenance.decoder_provenance(codec),
                                 {"liblc3_sha256": expected, "liblc3_filename": binary.name})
                binary.write_bytes(b"changed bytes")
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    provenance.decoder_provenance(codec)

    def test_ambiguous_or_missing_library_stops_replay(self):
        codec = SimpleNamespace(_lib=object(), sha256=None)
        with TemporaryDirectory() as tmp:
            for path in [Path("liblc3.so.1"), Path(tmp).resolve() / "absent.dll"]:
                with self.subTest(path=path), patch.object(provenance, "_decoder_path", return_value=path):
                    with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                        provenance.decoder_provenance(codec)


if __name__ == "__main__":
    unittest.main()
