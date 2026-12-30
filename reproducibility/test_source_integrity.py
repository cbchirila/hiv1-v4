"""Temporary-fixture checks; never run scientific analyses or touch real results."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from verify_source_integrity import verify_sources


class SourceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'reproducibility').mkdir()
        self.files = {'step1_example.py': b'VALUE = 42\r\n', 'input.smi': b'CC fixture\r\n',
                      '.gitattributes': b'*.py -text\n', '.gitignore': b'/results*/\n'}
        registry = {'version': 1, 'files': {'step1_example.py': {
            'current_sha256': hashlib.sha256(self.files['step1_example.py']).hexdigest()}}}
        self.files['checkpoint_source_compatibility.json'] = json.dumps(registry).encode()
        for name, data in self.files.items():
            (self.root / name).write_bytes(data)
        self.write_manifest()

    def write_manifest(self):
        records = {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                         'lf_sha256': hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()}
                   for name, data in self.files.items()}
        (self.root / 'reproducibility/source_integrity_v16.json').write_text(
            json.dumps({'version': 'v16-source-bytes-1', 'files': records}))

    def test_exact_sources_pass_without_writes(self):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(verify_sources(self.root), len(self.files))
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})

    def test_line_ending_conversion_is_rejected(self):
        p = self.root / 'step1_example.py'
        p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
        with self.assertRaisesRegex(ValueError, 'line endings changed'):
            verify_sources(self.root)

    def test_parameter_change_is_rejected(self):
        (self.root / 'step1_example.py').write_bytes(b'VALUE = 43\r\n')
        with self.assertRaisesRegex(ValueError, 'content changed'):
            verify_sources(self.root)

    def test_changed_input_is_preserved(self):
        p = self.root / 'input.smi'
        p.write_bytes(b'changed input')
        with self.assertRaisesRegex(ValueError, 'input.smi: content changed'):
            verify_sources(self.root)
        self.assertEqual(p.read_bytes(), b'changed input')

    def test_missing_attributes_is_rejected(self):
        (self.root / '.gitattributes').unlink()
        with self.assertRaisesRegex(ValueError, '.gitattributes: missing'):
            verify_sources(self.root)

    def test_missing_ignore_is_rejected(self):
        (self.root / '.gitignore').unlink()
        with self.assertRaisesRegex(ValueError, '.gitignore: missing'):
            verify_sources(self.root)

    def test_extra_root_python_file_is_rejected(self):
        (self.root / 'unexpected.py').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'inventory differs'):
            verify_sources(self.root)

    def test_manifest_cannot_override_checkpoint_registry(self):
        self.files['step1_example.py'] = b'VALUE = 43\r\n'
        (self.root / 'step1_example.py').write_bytes(self.files['step1_example.py'])
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'checkpoint source signature does not match'):
            verify_sources(self.root)

    def test_saved_progress_is_untouched_on_failure(self):
        p = self.root / 'results - step6.2g/checkpoint.bin'
        p.parent.mkdir(); p.write_bytes(b'saved-progress')
        stamp = p.stat().st_mtime_ns
        (self.root / '.gitattributes').unlink()
        with self.assertRaises(ValueError):
            verify_sources(self.root)
        self.assertEqual(p.read_bytes(), b'saved-progress')
        self.assertEqual(p.stat().st_mtime_ns, stamp)


if __name__ == '__main__':
    unittest.main(verbosity=2)
