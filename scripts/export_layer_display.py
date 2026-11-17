"""Export only approved display artifacts; never weights or raw tensors."""
import json
from pathlib import Path
from serve_layer_walkthrough import *
out=ROOT/'dashboard/public/layers';out.mkdir(parents=True,exist_ok=True)
report=json.loads(REPORT.read_text())
public={k:report[k] for k in ('architectureId','inputProvenance','revision','scales','checkpoints')}
public['samples']=[{'id':s['id'],'sourceRow':s['sourceRow']} for s in report['samples']]
public['pixelInspection']='Fixed native pixel (512, 512) in hosted preview; full-resolution arbitrary inspection remains local.'
(out/'manifest.json').write_text(json.dumps(public))
for sample in IDS:
 for epoch in (7,10):
  dest=out/sample/str(epoch);dest.mkdir(parents=True,exist_ok=True)
  data=capture(sample,epoch)
  for stage in STAGES:
   for ch in range(32 if stage in ('conv1','relu1','conv2','relu2') else 3 if stage=='conv3' else 1):
    (dest/f'{stage}-{ch}.png').write_bytes(texture(data,stage,ch,report['scales']))
  for role in ('input','reference'): (dest/f'{role}.png').write_bytes(png(image(sample,role)))
  (dest/'output.png').write_bytes(png(Image.fromarray(to_rgb(data['output']))))
  (dest/'archived.png').write_bytes(png(Image.open(EVIDENCE/f'panels/preview-{IDS.index(sample):02d}/prediction.jpg')))
  values={k:v[:,512,512].tolist() for k,v in data.items()}
  values['reference']=(np.array(image(sample,'reference'))[512,512]/255).tolist()
  (dest/'pixel.json').write_text(json.dumps({'values':values,'x':512,'y':512}))
  patch=np.array(image(sample,'input'))[509:516,509:516]
  (dest/'patch.png').write_bytes(png(Image.fromarray(patch).resize((224,224),Image.Resampling.NEAREST)))
  print(sample,epoch,flush=True)
