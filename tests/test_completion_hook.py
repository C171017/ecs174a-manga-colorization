import hashlib,json,tempfile,time,unittest
from pathlib import Path
from scripts.preview_completion_hook import wait_for_preview_delivery
from scripts.install_preview_hook import install

class CompletionHookTests(unittest.TestCase):
    def test_acknowledgement_and_expired_deadline(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,body in {'result.json':'{"status":"complete"}','config.json':'{}','best.pt':'fixture'}.items():
                (root/name).write_text(body)
            signature=hashlib.sha256(b''.join((root/name).read_bytes() for name in ['result.json','config.json','best.pt'])).hexdigest()
            ack=root/'.manga-preview-delivered.json';ack.write_text(json.dumps({'signature':signature}))
            wait_for_preview_delivery(root,time.monotonic()+60)
            self.assertTrue(json.loads((root/'preview-delivery.json').read_text())['delivered'])
            ack.unlink();start=time.monotonic();wait_for_preview_delivery(root,start+1)
            self.assertLess(time.monotonic()-start,1)
            self.assertFalse(json.loads((root/'preview-delivery.json').read_text())['delivered'])

    def test_install_is_idempotent_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'tinycnn_c').mkdir()
            original='def finish():\n    if True:\n        with log.open("a") as f: f.write(json.dumps({"kind": "stop", **result}) + "\\n")\n'
            path=root/'tinycnn_c/run.py';path.write_text(original)
            launcher=root/'start.sh';launcher.write_text('python -m tinycnn_c.run train')
            install(root,'# hook','# runner',launcher);first=path.read_text()
            install(root,'# hook','# runner',launcher)
            self.assertEqual(first,original)
            self.assertEqual(path.read_text(),original)
            self.assertEqual(launcher.read_text(),'python -m manga_sync_runner train')


if __name__=='__main__':unittest.main()
