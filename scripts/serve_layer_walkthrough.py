"""Local, read-only activation service. No weights or raw archives are served.

Run --verify first to compute locked scales and numerical evidence for all 12 passes.
Only the six approved samples and two recorded checkpoints are accepted by the API.
"""
import argparse
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / '.training-state/runpod-import/c-v1.00'
EVIDENCE = ARCHIVE / 'evidence'
NATIVE = ARCHIVE / 'native-inputs'
REPORT = ARCHIVE / 'layers-verification.json'
STAGES = ('input', 'conv1', 'relu1', 'conv2', 'relu2', 'conv3', 'output')
IDS = [f'shadows-house-page-{i:02d}' for i in range(1,7)]
BEST_SHA = '0fb11802be4c4c8226247b79b066d380535518100ffcb41c8fcd8bd72e19085c'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVIDENCE / 'source'))
import unet_layer_capture as unet

torch.set_num_threads(4)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def image(sample, role): return Image.open(NATIVE/f'{sample}-{role}.png')
def to_rgb(t): return np.rint(t.clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)

@lru_cache(maxsize=2)
def checkpoint(epoch):
    from tinycnn_c.model import TinyCNN

    path=EVIDENCE/'run'/('best.pt' if epoch==7 else 'latest.pt')
    if epoch==7: assert sha(path)==BEST_SHA
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert (state['epoch'],state['step']) == ((7,32396) if epoch==7 else (10,46280))
    assert state['config']['output_activation']=='identity'
    assert state['config']['channels']==[1,32,32,3]
    model=TinyCNN().eval(); model.load_state_dict(state['model'],strict=True)
    assert sum(p.numel() for p in model.parameters())==10435
    for layer in (model[0],model[2],model[4]):
        assert layer.kernel_size==(3,3) and layer.stride==(1,1)
        assert layer.padding==(1,1) and layer.dilation==(1,1) and layer.bias is not None
    assert isinstance(model[1],torch.nn.ReLU) and isinstance(model[3],torch.nn.ReLU)
    assert isinstance(model[5],torch.nn.Identity)
    return model, {'epoch':epoch,'step':state['step'],'sha256':sha(path)}

# One capture at a time bounds resident memory; requests are serialized by HTTPServer.
def input_tensor(sample):
    return torch.from_numpy(np.array(image(sample,'input').convert('L'),dtype=np.float32))[None,None]/255

def unet_checkpoints(architecture):
    directory = ROOT / '.training-state/unet-checkpoints' / architecture
    checkpoints = {}
    for filename in ('best.pt', 'latest.pt'):
        path = directory / filename
        if path.is_file():
            _, metadata = unet.load_checkpoint(path, architecture)
            checkpoints.setdefault(metadata['epoch'], (path, metadata))
    return checkpoints

@lru_cache(maxsize=1)
def capture_unet(sample, architecture, path):
    model, _ = unet.load_checkpoint(path, architecture)
    return unet.capture(model, input_tensor(sample))

@lru_cache(maxsize=1)
def capture(sample,epoch):
    assert sample in IDS and epoch in (7,10)
    model,_=checkpoint(epoch)
    x=input_tensor(sample)
    outputs={'input':x[0]}
    with torch.inference_mode():
        for name,layer in zip(STAGES[1:],model):
            x=layer(x); outputs[name]=x[0].clone()
    return outputs

def verify():
    provenance=json.loads((NATIVE/'provenance.json').read_text())
    assert [s['id'] for s in provenance['samples']]==IDS
    rows=json.loads((EVIDENCE/'run/validation-007/previews.json').read_text())
    bundle=json.loads(next((ARCHIVE/'export').glob('*-current.bundle.json')).read_text())
    assert [s['id'] for s in bundle['runs'][0]['samples']]==IDS
    assert bundle['runs'][0]['architectureId']=='runpod-tinycnn-c-v1-00'
    scales={'conv1':0.0,'conv2':0.0}; checks=[]
    panel_manifest=json.loads((EVIDENCE/'panel-manifest.json').read_text())
    for i,sample in enumerate(IDS):
        p=provenance['samples'][i]
        assert p['sourceRow']==rows[i]['id']==f'data/train-00036-of-00043.parquet:1:{70+i}'
        for role in ('input','reference'):
            assert hashlib.sha256(image(sample,role).tobytes()).hexdigest()==p['files'][role]['decodedPixelSha256']
        for epoch in (7,10):
            out=capture(sample,epoch)
            shapes={k:list(v.shape) for k,v in out.items()}
            assert [shapes[k][0] for k in STAGES]==[1,32,32,32,32,3,3]
            assert all(s[1:]==[1024,1024] for s in shapes.values())
            assert all(torch.isfinite(v).all() for v in out.values())
            assert torch.equal(out['conv1'].clamp_min(0),out['relu1'])
            assert torch.equal(out['conv2'].clamp_min(0),out['relu2'])
            assert torch.equal(out['conv3'],out['output'])
            with torch.inference_mode():
                direct=checkpoint(epoch)[0](out['input'][None])[0]
            assert torch.equal(direct,out['output'])
            for key in scales: scales[key]=max(scales[key],float(out[key].abs().max()))
            check={'sample':sample,'epoch':epoch,'shapes':shapes,'reluMaxError':0,'rgbForwardMaxError':0}
            if epoch==7:
                prediction=Image.fromarray(to_rgb(out['output']))
                # Display copies are lossy; this is an approximate archival comparison only.
                archived=np.asarray(Image.open(EVIDENCE/f'panels/preview-{i:02d}/prediction.jpg')).astype(float)
                resized=np.asarray(prediction.resize((768,768),Image.Resampling.LANCZOS)).astype(float)
                check['archivedJpegMAE255']=float(np.abs(resized-archived).mean())
                assert check['archivedJpegMAE255'] < 4
                original=EVIDENCE/f'run/validation-007/preview-{i:02d}.png'
                if original.exists():
                    assert sha(original)==panel_manifest[i]['source_sha256']
                    native=np.asarray(Image.open(original))
                    assert np.array_equal(native[:,:1024,0],np.asarray(image(sample,'input')))
                    assert np.array_equal(native[:,2048:],np.asarray(image(sample,'reference')))
                    delta=np.abs(native[:,1024:2048].astype(int)-np.array(prediction).astype(int))
                    check['nativeArchivedMaxError255']=int(delta.max())
                    check['nativeArchivedDifferentFraction']=float((delta!=0).mean())
                    assert delta.max()<=1
            checks.append(check)
            print(sample,epoch,'verified',flush=True)
    report={'architectureId':'runpod-tinycnn-c-v1-00','inputProvenance':'Exact pinned source rows; grayscale bw_image / 255; native 1024 × 1024; no resize before inference.','revision':provenance['revision'],'scales':scales,'checkpoints':[checkpoint(e)[1] for e in (7,10)],'samples':provenance['samples'],'checks':checks}
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    return report

def png(im):
    b=io.BytesIO(); im.save(b,format='PNG'); return b.getvalue()

def texture(out,stage,channel,scales,unet_mode=False):
    if stage in ('input','output'):
        im=Image.fromarray(to_rgb(out['output'])) if stage=='output' else Image.fromarray(np.rint(out['input'][0].numpy()*255).astype(np.uint8))
    else:
        field=out['output'] if unet_mode and stage=='conv3' else out[stage]
        stride=max(1, (max(field.shape[-2:])+383)//384)
        a=field[channel].numpy()[::stride,::stride]
        if stage=='conv3':
            rgb=np.zeros((*a.shape,3)); rgb[:,:,channel]=np.clip(a,0,1)*255
        else:
            limit=1.0 if unet_mode else scales['conv1' if stage in ('conv1','relu1') else 'conv2']
            t=np.clip(a/limit,-1,1)[...,None]
            zero=np.array([241,241,230]); positive=np.array([28,109,80]); negative=np.array([96,77,161])
            rgb=zero+(np.where(t>=0,positive,negative)-zero)*np.abs(t)
        im=Image.fromarray(np.rint(rgb).astype(np.uint8))
    im.thumbnail((384,384),Image.Resampling.NEAREST)
    return png(im)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            # Same-origin dev proxy only. Do not offer CORS or arbitrary file paths.
            if self.headers.get('Host','').split(':')[0] not in ('127.0.0.1','localhost'):
                self.send_error(403); return
            url=urlparse(self.path); args=parse_qs(url.query)
            architecture = args.get('architecture', [self.server.report['architectureId']])[0]
            unet_mode = architecture in unet.ARCHITECTURES
            if not unet_mode and architecture != self.server.report['architectureId']:
                raise ValueError('Unknown architecture')
            available = unet_checkpoints(architecture) if unet_mode else {}
            if url.path=='/manifest':
                report = self.server.report
                if unet_mode:
                    report = {key: report[key] for key in ('samples', 'inputProvenance', 'revision')}
                    report.update(architectureId=architecture, checkpoints=[item[1] for item in available.values()])
                self.respond(json.dumps(report).encode(),'application/json'); return
            sample=args.get('sample',[IDS[2]])[0]; epoch=int(args.get('epoch',['7'])[0])
            if sample not in IDS or epoch not in (available if unet_mode else (7,10)):
                raise ValueError('Unknown sample or checkpoint')
            def get_outputs():
                if unet_mode:
                    return capture_unet(sample, architecture, available[epoch][0])
                return capture(sample, epoch)
            if url.path=='/image':
                role=args.get('role',['reference'])[0]
                if role in ('input','reference'): im=image(sample,role)
                elif role=='archived' and not unet_mode: im=Image.open(EVIDENCE/f'panels/preview-{IDS.index(sample):02d}/prediction.jpg')
                elif role=='output': im=Image.fromarray(to_rgb(get_outputs()['output']))
                else: raise ValueError('Unknown image role')
                self.respond(png(im),'image/png'); return
            if url.path in ('/pixel','/patch'):
                x=int(args.get('x',['512'])[0]); y=int(args.get('y',['512'])[0])
                if not (0<=x<1024 and 0<=y<1024): raise ValueError('Invalid pixel')
                if url.path=='/patch':
                    padded=np.pad(np.array(image(sample,'input')),3)
                    self.respond(png(Image.fromarray(padded[y:y+7,x:x+7]).resize((224,224),Image.Resampling.NEAREST)),'image/png'); return
                out=get_outputs()
                # Use the corresponding spatial cell at each encoder/decoder scale.
                values={k:v[:,y*v.shape[-2]//1024,x*v.shape[-1]//1024].tolist() for k,v in out.items()}
                values['reference']=(np.array(image(sample,'reference'))[y,x]/255).tolist()
                self.respond(json.dumps({'sample':sample,'epoch':epoch,'x':x,'y':y,'values':values}).encode(),'application/json'); return
            if url.path=='/texture':
                stage=args.get('stage',['conv1'])[0]
                allowed=(*unet.STAGES, 'conv3') if unet_mode else STAGES
                if stage not in allowed: raise ValueError('Invalid stage')
                channel=int(args.get('channel',['0'])[0])
                out=get_outputs()
                field=out['output'] if stage=='conv3' and unet_mode else out[stage]
                if not 0 <= channel < field.shape[0]: raise ValueError('Invalid channel')
                self.respond(texture(out,stage,channel,self.server.report['scales'],unet_mode),'image/png'); return
            self.send_error(404)
        except (ValueError,KeyError,AssertionError) as e:
            self.respond(json.dumps({'error':str(e)}).encode(),'application/json',400)
        except Exception as e:
            print(type(e).__name__,str(e),flush=True); self.send_error(500,'Activation unavailable')
    def respond(self,body,kind,status=200):
        self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers()
        try: self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError): pass
    def log_message(self,*args): pass

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--verify',action='store_true'); parser.add_argument('--port',type=int,default=8766); args=parser.parse_args()
    if args.verify: verify(); return
    report=json.loads(REPORT.read_text())
    for cp in report['checkpoints']: assert checkpoint(cp['epoch'])[1]==cp
    for sample in report['samples']:
        for role in ('input','reference'):
            assert hashlib.sha256(image(sample['id'],role).tobytes()).hexdigest()==sample['files'][role]['decodedPixelSha256']
    server=HTTPServer(('127.0.0.1',args.port),Handler); server.report=report
    print(f'Local activation service: http://127.0.0.1:{args.port}',flush=True); server.serve_forever()

if __name__=='__main__': main()
