"""Setup contracts only; mocked installers never install packages or load a model."""
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PINS = dict(line.split('==', 1) for line in (ROOT / 'requirements.txt').read_text().splitlines() if '==' in line and not line.startswith('#'))


class SetupPins(unittest.TestCase):
    def setup_sources(self):
        for path in sorted((ROOT / 'notebook').glob('*.ipynb')):
            notebook = json.loads(path.read_text(encoding='utf-8'))
            source = ''.join(notebook['cells'][5]['source'])
            yield path.name, source.split('import numpy as np', 1)[0]
        source = (ROOT / 'training/reproduce.py').read_text(encoding='utf-8')
        yield 'training/reproduce.py', source[source.index('import os, sys'):].split('import numpy as np', 1)[0]

    def run_setup(self, source, missing=(), wrong=None):
        def version(name):
            if name in missing:
                raise importlib.metadata.PackageNotFoundError(name)
            return (wrong or {}).get(name, PINS[name])
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {'HELPY_PROJECT_ROOT': temporary}), \
                 patch.object(importlib.metadata, 'version', side_effect=version), \
                 patch.object(importlib.util, 'find_spec', return_value=object()), \
                 patch.object(subprocess, 'check_call') as installer:
                namespace = {}
                exec(compile(source, '<setup-only>', 'exec'), namespace)
                return namespace, installer.call_args_list

    def test_direct_pins_match_requirements_in_both_notebooks_and_training(self):
        for name, source in self.setup_sources():
            with self.subTest(source=name):
                namespace, calls = self.run_setup(source)
                self.assertEqual({**namespace['PINS'], 'torch': '2.8.0'}, PINS)
                self.assertEqual(calls, [])

    def test_missing_support_packages_have_exact_install_versions(self):
        missing = ('huggingface-hub', 'safetensors', 'psutil', 'ipykernel', 'ipython')
        for name, source in self.setup_sources():
            with self.subTest(source=name):
                _, calls = self.run_setup(source, missing=missing)
                self.assertEqual(len(calls), 1)
                self.assertEqual(set(calls[0].args[0][4:]), {name + '==' + PINS[name] for name in missing})

    def test_incompatible_loader_fails_before_install(self):
        for name, source in self.setup_sources():
            with self.subTest(source=name), self.assertRaisesRegex(RuntimeError, 'Prepare huggingface-hub==2.5.0'):
                self.run_setup(source, wrong={'huggingface-hub': '0.25.0'})

    def test_training_cli_exits_without_authorization(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, str(ROOT / 'training/reproduce.py')], cwd=temporary, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Training is disabled', result.stderr)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_both_notebooks_block_unapproved_reproduction(self):
        for path in (ROOT / 'notebook').glob('*.ipynb'):
            source = ''.join(json.loads(path.read_text(encoding='utf-8'))['cells'][4]['source'])
            with self.subTest(notebook=path.name), patch.dict(os.environ, {'HELPY_EXECUTION_MODE': 'REPRODUCE'}, clear=True):
                with self.assertRaisesRegex(RuntimeError, 'HELPY_ALLOW_TRAINING=YES'):
                    exec(compile(source, '<mode-selection-only>', 'exec'), {})

    def test_self_contained_name_is_first_default_candidate(self):
        import ast
        path = ROOT / 'notebook/Elice_Helpy_Learning_Assistant_SELF_CONTAINED.ipynb'
        source = ''.join(json.loads(path.read_text(encoding='utf-8'))['cells'][5]['source'])
        node = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == '_notebook_candidates' for target in node.targets))
        namespace = {'Path': Path, 'PROJECT_ROOT': ROOT, 'os': os}
        with patch.dict(os.environ, {}, clear=True):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<candidate-selection-only>', 'exec'), namespace)
        self.assertEqual(namespace['_notebook_candidates'][0].name, path.name)


if __name__ == '__main__':
    unittest.main()
