"""Collect completed training sessions over existing SSH and update local Manga Lab.

No GPU control calls. A durable receipt is written only after dashboard readback.
"""
from __future__ import annotations
import argparse, base64, fcntl, hashlib, json, os, shlex, subprocess, sys, tarfile, tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = r'''
import hashlib,json,os,sys
from pathlib import Path
c=json.loads(base64.b64decode(sys.argv[1]))
found=[]
for base in c['roots']:
 root=Path(base).expanduser()
 if not root.exists():continue
 for folder,dirs,files in os.walk(root):
  dirs[:]=[d for d in dirs if d not in ['.git','.venv','venv','node_modules','datasets','data','__pycache__']]
  if 'result.json' not in files:continue
  p=Path(folder)
  try:
   r=json.loads((p/'result.json').read_text())
   if r.get('status')!='complete' or not r.get('best_epoch') or not (p/'best.pt').exists():continue
   required=['config.json','data.json','source.json','environment.json','metrics.jsonl']
   if not all((p/x).is_file() for x in required):continue
   if not (p/('validation-%03d'%r['best_epoch'])/'previews.json').is_file():continue
   signature=hashlib.sha256((p/'result.json').read_bytes()+(p/'config.json').read_bytes()+(p/'best.pt').read_bytes()).hexdigest()
   preview_dir=p/('validation-%03d'%r['best_epoch']);previews=json.loads((preview_dir/'previews.json').read_text())
   available=sum((preview_dir/row['file']).is_file() for row in previews)
   run_signature=signature
   signature=hashlib.sha256((run_signature+':'+str(available)+':'+str(len(previews))).encode()).hexdigest()
   found.append({'path':str(p),'signature':signature,'run_signature':run_signature})
  except (OSError,ValueError,KeyError):continue
print(json.dumps(found))
'''.replace('import hashlib,json,os,sys','import base64,hashlib,json,os,sys')

FETCH = r'''
import base64,hashlib,io,json,sys,tarfile
from pathlib import Path
from PIL import Image
c=json.loads(base64.b64decode(sys.argv[1]));p=Path(c['path']).resolve()
if not any(p.is_relative_to(Path(r).expanduser().resolve()) for r in c['roots']):raise ValueError('Path outside configured roots')
r=json.loads((p/'result.json').read_text());d=p/('validation-%03d'%r['best_epoch'])
rows=json.loads((d/'previews.json').read_text())
if not isinstance(rows,list) or not 1<=len(rows)<=100:raise ValueError('Invalid preview count')
records=[];available=[];missing=[];requested=len(rows)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 def add(name,body,mtime=0):
  h=tarfile.TarInfo(name);h.size=len(body);h.mtime=mtime;t.addfile(h,io.BytesIO(body))
 for name in ['result.json','config.json','data.json','source.json','environment.json','metrics.jsonl','best.pt']:
  f=p/name
  if f.stat().st_size>100_000_000:raise ValueError('Artifact too large')
  add(name,f.read_bytes(),f.stat().st_mtime)
 for row in rows:
  if row.get('panels')!=['input','prediction','target']:raise ValueError('Unknown panel order')
  f=(d/row['file']).resolve()
  if not f.is_relative_to(d.resolve()):raise ValueError('Invalid preview path')
  if not f.is_file():missing.append(row['file']);continue
  raw=f.read_bytes();image=Image.open(io.BytesIO(raw)).convert('RGB')
  if image.width%3:raise ValueError('Unaligned triptych')
  width=image.width//3;panels=[]
  for i in range(3):
   panel=image.crop((i*width,0,(i+1)*width,image.height));panel.thumbnail((512,512),Image.Resampling.LANCZOS);panels.append(panel)
  canvas=Image.new('RGB',(panels[0].width*3,panels[0].height))
  for i,panel in enumerate(panels):canvas.paste(panel,(i*panel.width,0))
  out=io.BytesIO();canvas.save(out,'JPEG',quality=87,subsampling=0,optimize=True)
  body=out.getvalue();name=Path(row['file']).stem+'.jpg';add(d.name+'/'+name,body)
  records.append({'original_file':row['file'],'source_sha256':hashlib.sha256(raw).hexdigest(),'display_file':name,'display_sha256':hashlib.sha256(body).hexdigest(),'transform':'Each panel resized to maximum 512px; JPEG quality 87; no color edits'})
  row['file']=name;available.append(row)
 add('collection-status.json',json.dumps({'requested':requested,'available':len(available),'missing':missing}).encode())
 add(d.name+'/previews.json',(json.dumps(available)+'\n').encode())
 add('transport.json',(json.dumps(records,indent=2)+'\n').encode())
'''

ACK = r'''
import base64,hashlib,json,sys
from pathlib import Path
c=json.loads(base64.b64decode(sys.argv[1]));p=Path(c['path']).resolve()
if not any(p.is_relative_to(Path(r).resolve()) for r in c['roots']):raise ValueError('Invalid acknowledgement path')
signature=hashlib.sha256((p/'result.json').read_bytes()+(p/'config.json').read_bytes()+(p/'best.pt').read_bytes()).hexdigest()
if signature!=c.get('run_signature',c['signature']):raise ValueError('Run changed before acknowledgement')
t=p/'.manga-preview-delivered.tmp';t.write_text(json.dumps({'signature':signature}));t.replace(p/'.manga-preview-delivered.json')
print('acknowledged')
'''

def acknowledge(source,session):
    if source.get('acknowledge'):
        remote(source,ACK,{**source,**session},timeout=60)

def remote(source, code, args, *, output=None, timeout=240):
    if source.get('kind')=='jupyter':
        from jupyter_transport import execute
        body=execute(source,code,args,timeout=min(timeout,180))
        if output is not None:output.write(body);return None
        return body
    encoded=base64.b64encode(json.dumps(args).encode()).decode()
    command=shlex.join([source.get('python','python3'),'-c',code,encoded])
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',source['host'],command],
                          stdout=output or subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    if result.returncode:raise RuntimeError('SSH collector failed (check host connectivity and configured Python/Pillow)')
    return result.stdout

def atomic(path, value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def cycle(config, state_root):
    from manga_tracking.delivery import DashboardClient
    client=DashboardClient(config.get('dashboard_url','http://127.0.0.1:5173'))
    if not client.local:raise ValueError('This collector targets the local dashboard only')
    receipt_file=state_root/'receipts.json'
    receipts=json.loads(receipt_file.read_text()) if receipt_file.exists() else {}
    exporter_hash=hashlib.sha256((ROOT/'scripts/export_runpod_session.py').read_bytes()).hexdigest()
    status={'checked_at':datetime.now(timezone.utc).isoformat(),'imported':[],'errors':[]}
    for source in config['sources']:
        try: sessions=json.loads(remote(source,SCAN,source))
        except Exception as exc:
            status['errors'].append({'source':source['name'],'error':type(exc).__name__});continue
        for session in sessions:
            key=source['name']+':'+session['signature']
            if key in receipts and receipts[key].get('exporter_sha256')==exporter_hash:
                try:acknowledge(source,session)
                except Exception:status['errors'].append({'source':source['name'],'error':'Acknowledgement failed; retrying'})
                continue
            directory=state_root/'sessions'/session['signature'];directory.mkdir(parents=True,exist_ok=True)
            try:
                archive=directory/'transfer.tar.gz'
                evidence=directory/'evidence'
                if key not in receipts or not (evidence/'best.pt').exists():
                    with archive.open('wb') as out:remote(source,FETCH,{**source,**session},output=out)
                    evidence.mkdir(exist_ok=True)
                    with tarfile.open(archive) as tf:tf.extractall(evidence,filter='data')
                signature=hashlib.sha256((evidence/'result.json').read_bytes()+(evidence/'config.json').read_bytes()+(evidence/'best.pt').read_bytes()).hexdigest()
                if signature!=session.get('run_signature',session['signature']):raise ValueError('Run changed during collection; retry next cycle')
                output=directory/'export'
                subprocess.run([sys.executable,str(ROOT/'scripts/export_runpod_session.py'),
                                '--run-dir',str(evidence),'--output-dir',str(output),'--make-current'],
                               check=True,capture_output=True,text=True,timeout=120)
                result=client.import_directory(output)
                receipts[key]={'exporter_sha256':exporter_hash,'path':session['path'],'imported_at':datetime.now(timezone.utc).isoformat(),**result}
                atomic(receipt_file,receipts);status['imported'].append(key)
                acknowledge(source,session)
            except Exception as exc:
                status['errors'].append({'source':source['name'],'session':session['path'],'error':type(exc).__name__})
    atomic(state_root/'status.json',status)
    print(json.dumps(status),flush=True)
    return not status['errors']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--state-dir',type=Path,default=ROOT/'.training-state/automatic-sync')
    args=parser.parse_args();args.state_dir.mkdir(parents=True,exist_ok=True)
    with (args.state_dir/'lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        cycle(json.loads(args.config.read_text()),args.state_dir)

if __name__=='__main__':
    sys.path.insert(0,str(ROOT));main()
