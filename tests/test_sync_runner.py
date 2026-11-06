"""The completion wrapper must preserve trainer bytes and failure behavior."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class SyncRunnerTest(unittest.TestCase):
    def test_wrapper_keeps_trainer_and_respects_mode_failure_deadline(self):
        source = Path(__file__).resolve().parents[1]/'scripts/manga_sync_runner.py'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root/'tinycnn_c'
            package.mkdir()
            (package/'__init__.py').write_text('')
            (root/'manga_sync_runner.py').write_bytes(source.read_bytes())
            (root/'preview_completion_hook.py').write_text(
                'import json,time\n'
                'def wait_for_preview_delivery(out,deadline,max_seconds):\n'
                ' (out/"ack.json").write_text(json.dumps({"limit":max_seconds,"remaining":deadline-time.monotonic()}))\n')
            trainer = package/'run.py'
            trainer.write_text(
                'import argparse,json\nfrom pathlib import Path\n'
                'p=argparse.ArgumentParser();p.add_argument("mode");p.add_argument("--out");'
                'p.add_argument("--max-minutes");p.add_argument("--fail",action="store_true");a=p.parse_args()\n'
                'o=Path(a.out);o.mkdir(exist_ok=True);(o/"result.json").write_text(json.dumps({"status":"complete"}))\n'
                'if a.fail: raise RuntimeError("fixture failure")\n')
            before = hashlib.sha256(trainer.read_bytes()).hexdigest()
            for name,mode,minutes,fail,called in [
                ('success','train',2,False,True),
                ('diagnostic','diagnostic',2,False,False),
                ('failure','train',2,True,False),
                ('deadline','train',.001,False,False),
            ]:
                with self.subTest(name=name):
                    out=root/name
                    command=[sys.executable,'-m','manga_sync_runner',mode,'--out',str(out),'--max-minutes',str(minutes)]
                    if fail: command.append('--fail')
                    result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=10)
                    self.assertEqual(result.returncode != 0,fail)
                    self.assertEqual((out/'ack.json').exists(),called)
                    if called:
                        receipt=json.loads((out/'ack.json').read_text())
                        self.assertEqual(receipt['limit'],75)
                        self.assertGreater(receipt['remaining'],0)
                        self.assertLessEqual(receipt['remaining'],120)
            self.assertEqual(hashlib.sha256(trainer.read_bytes()).hexdigest(),before)


if __name__=='__main__':
    unittest.main()
