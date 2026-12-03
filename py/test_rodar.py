import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import rodar


class RodarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='lampiao-rodar-test-')
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, 'export')
        self.script = os.path.join(self.tmp.name, 'scene.py')
        self.output = io.StringIO()
        patches = [
            mock.patch.dict(os.environ),
            mock.patch.object(sys, 'path', sys.path.copy()),
            mock.patch.dict(sys.modules, {
                'lampiao_bpy': types.ModuleType('lampiao_bpy'),
                'lampiao_real': types.ModuleType('lampiao_real'),
            }),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        export = mock.patch.object(rodar.runpy, 'run_path')
        self.export = export.start()
        self.addCleanup(export.stop)
        renderer = mock.patch.object(rodar.subprocess, 'call', return_value=0)
        self.renderer = renderer.start()
        self.addCleanup(renderer.stop)

    def run_bridge(self, ours=(), theirs=()):
        argv = ['rodar.py', self.script, '--out', self.out, '--bin', 'lampiao-test',
                *ours, '--', *theirs]
        with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(self.output):
            rodar.main()

    def test_default_qa_and_cover_rerender_without_skip_existing(self):
        for args in (('--mode', 'long'), ('--mode', 'short'), ('--qa',), ('--capa',)):
            with self.subTest(args=args):
                self.renderer.reset_mock()
                with self.assertRaises(SystemExit) as result:
                    self.run_bridge(theirs=args)
                self.assertEqual(result.exception.code, 0)
                self.renderer.assert_called_once_with([
                    'lampiao-test', 'render', os.path.join(self.out, 'scene.json'),
                    os.path.join(self.out, 'frames.jsonl'), '--out', os.path.join(self.out, 'frames'),
                ])
        self.assertIn('regravando os quadros selecionados', self.output.getvalue())
        self.assertIn('sem retomada automática', self.output.getvalue())

    def test_custom_frames_directory_is_preserved(self):
        frames = os.path.join(self.tmp.name, 'selected frames')
        with self.assertRaises(SystemExit) as result:
            self.run_bridge(ours=('--frames-dir', frames), theirs=('--start', '10', '--end', '12'))
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(self.renderer.call_args.args[0][-2:], ['--out', frames])
        self.assertNotIn('--skip-existing', self.renderer.call_args.args[0])
        self.export.assert_called_once_with(self.script, run_name='__main__')

    def test_renderer_failure_and_signal_are_propagated(self):
        for returncode in (1, 7, -15):
            with self.subTest(returncode=returncode):
                self.renderer.return_value = returncode
                with self.assertRaises(SystemExit) as result:
                    self.run_bridge()
                self.assertEqual(result.exception.code, returncode)

    def test_missing_binary_is_not_reported_as_success(self):
        self.renderer.side_effect = FileNotFoundError('missing lampiao')
        with self.assertRaises(FileNotFoundError):
            self.run_bridge()

    def test_export_only_and_dry_do_not_render(self):
        self.run_bridge(ours=('--so-exportar',))
        self.run_bridge(theirs=('--dry',))
        self.renderer.assert_not_called()
        self.assertNotIn('regravando', self.output.getvalue())

    def test_export_failure_does_not_launch_renderer(self):
        self.export.side_effect = RuntimeError('export failed')
        with self.assertRaises(RuntimeError):
            self.run_bridge()
        self.renderer.assert_not_called()
        self.assertNotIn('cena exportada', self.output.getvalue())


if __name__ == '__main__':
    unittest.main()
