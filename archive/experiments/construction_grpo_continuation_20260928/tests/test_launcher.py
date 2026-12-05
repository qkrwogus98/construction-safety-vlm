"""Regression checks for shared-device logging and graceful trainer exit handling."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('continuation_launcher',ROOT/'tools/launch.py')
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_gpu_resource_log_has_no_timestamp_collision(self):
        """Resource timestamps must not collide with the event logger's timestamp."""
        with patch.object(launcher.subprocess,'check_output',side_effect=['100, 1000','42']):
            state=launcher.gpu_state()
        self.assertIn('measured_at',state)
        self.assertNotIn('time',state)
        launcher.log('resource_test',**state)

    def test_graceful_exit_is_stopped_not_failed(self):
        """A checkpoint-boundary exit 130 is an expected stopped training state."""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.multiple(launcher,EXP=root,ROOT=root,VERIFY=root/'verification',
                                STATUS=root/'STATUS.json',STOP_REQUESTED=False,CURRENT_CHILD=None):
                launcher.run_child([sys.executable,'-c','raise SystemExit(130)'],
                                   'train',(0,130),gpu=False)
                result=json.loads((root/'STATUS.json').read_text())
                self.assertEqual(result['status'],'stopped')
                self.assertEqual(result['exit_code'],130)


if __name__=='__main__':
    unittest.main()
