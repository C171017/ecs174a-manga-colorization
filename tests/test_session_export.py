"""Archive export tests; temporary fixtures never reach a dashboard."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image

spec = importlib.util.spec_from_file_location("session_export", Path(__file__).resolve().parents[1]/"scripts/export_runpod_session.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class SessionExportTest(unittest.TestCase):
    def fixture(self, root, *, channels=(1, 32, 32, 3), kernel=3, activation="identity"):
        config = dict(channels=list(channels), kernel_size=kernel, bias=True,
            output_activation=activation, dataset_revision="a"*40, loss="l1", seed=42,
            batch_size=2, learning_rate=.001, precision="fp32", crop_hw=[256,256])
        code = {"model.py":"b"*64}
        manifest = "c"*64
        model = torch.nn.Sequential(torch.nn.Conv2d(channels[0], channels[1], kernel, padding=kernel//2),
            torch.nn.ReLU(), torch.nn.Conv2d(channels[1], channels[2], kernel, padding=kernel//2),
            torch.nn.ReLU(), torch.nn.Conv2d(channels[2], channels[3], kernel, padding=kernel//2))
        checkpoint = dict(model=model.state_dict(), config=config, code=code, manifest_sha256=manifest,
                          epoch=1, step=25, best_mae=.1)
        torch.save(checkpoint, root/"best.pt")
        values = dict(config=config, source={"code":code}, data={"manifest_sha256":manifest},
            environment={"gpu":"TEST FIXTURE — not actual hardware"},
            result=dict(status="complete", best_epoch=1, best_validation_mae=.1, completed_epoch=1,
                        steps=25, elapsed_seconds=7.5))
        for name,value in values.items():
            (root/(name+".json")).write_text(json.dumps(value))
        (root/"metrics.jsonl").write_text(json.dumps(dict(kind="epoch", epoch=1, step=25, train_loss=.2,
            validation=dict(mae=.1,mse=.02,images=2,prediction_clipping=False)))+"\n")
        previews = root/"validation-001"
        previews.mkdir()
        strip = Image.new("RGB", (1800,800))
        for index,color in enumerate(("red","green","blue")):
            strip.paste(Image.new("RGB",(600,800),color),(index*600,0))
        strip.save(previews/"example.png")
        (previews/"previews.json").write_text(json.dumps([dict(id="test-only-row:1",file="example.png",panels=["input","prediction","target"])]))
        return checkpoint

    def test_deterministic_export_and_image_panel_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"run";root.mkdir();output=Path(tmp)/"export"
            self.fixture(root)
            first=exporter.export_session(root,output)
            before={p.name:p.read_bytes() for p in output.rglob('*') if p.is_file()}
            second=exporter.export_session(root,output)
            self.assertEqual(first,second)
            self.assertEqual(before,{p.name:p.read_bytes() for p in output.rglob('*') if p.is_file()})
            bundle=json.loads(Path(first['bundle']).read_text())
            run=bundle['runs'][0]
            self.assertEqual(run['durationSeconds'],7.5)
            self.assertEqual(run['history'],[dict(step=25,train=.2,validation=.1)])
            architecture=bundle['architectures'][0]
            count=sum(n['kernel']**2*n['inChannels']*n['shape'][2]+n['shape'][2] for n in architecture['nodes'] if n['type']=='conv')
            self.assertEqual(count,10435)
            for label,channel in [('input',0),('prediction',1),('target',2)]:
                with Image.open(output/run['samples'][0][label]) as image:
                    self.assertEqual(max(image.size),512)
                    pixel=image.getpixel((5,5))
                    self.assertEqual(max(range(3),key=lambda c:pixel[c]),channel)

    def test_topology_variants_and_parameter_counts(self):
        for kernel,activation in ((3,"identity"),(5,"sigmoid")):
            config=dict(channels=[1,16,16,3],kernel_size=kernel,bias=True,output_activation=activation,loss="l1")
            architecture=exporter.architecture_for(config,"1970-01-01T00:00:00.000Z")
            expected=sum(kernel**2*a*b+b for a,b in zip(config['channels'],config['channels'][1:]))
            actual=sum(n['kernel']**2*n['inChannels']*n['shape'][2]+n['shape'][2] for n in architecture['nodes'] if n['type']=='conv')
            self.assertEqual(actual,expected)
            self.assertEqual(any(n['id']=='sigmoid' for n in architecture['nodes']),activation=='sigmoid')

    def test_checkpoint_mismatch_rejected_before_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoint=self.fixture(root)
            checkpoint['step']=26
            torch.save(checkpoint,root/'best.pt')
            with self.assertRaisesRegex(ValueError,'epoch/step/MAE'):
                exporter.export_session(root,root/'export')
            self.assertFalse((root/'export').exists())

    def test_explicit_synthetic_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            source=json.loads((root/'source.json').read_text());source['kind']='synthetic'
            (root/'source.json').write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError,'Synthetic'):
                exporter.export_session(root,root/'export')


if __name__=='__main__':
    unittest.main()
