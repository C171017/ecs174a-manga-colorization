"""Bounded execution of the collector's own read-only commands over Jupyter."""
import base64, json, time, uuid
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode

def execute(source, code, args, timeout=120):
    import websocket
    auth=json.loads(Path(source['credentials_file']).read_text())
    base=auth['base_url'].rstrip('/'); token=auth['token']
    if not base.startswith('https://') or not base.endswith('.proxy.runpod.net'):
        raise ValueError('Unapproved Jupyter origin')
    def request(path, method='GET', data=None):
        req=Request(base+path+('\u0026' if '?' in path else '?')+urlencode({'token':token}), data=None if data is None else json.dumps(data).encode(),method=method,
                    headers={'Authorization':'token '+token,'Content-Type':'application/json','User-Agent':'Mozilla/5.0 MangaLab Sync'})
        with urlopen(req,timeout=25) as response:
            body=response.read();return json.loads(body) if body else None
    kernel=request('/api/kernels','POST',{'name':'python3'})['id']; ws=None
    try:
        session=uuid.uuid4().hex; message=uuid.uuid4().hex
        ws=websocket.create_connection(base.replace('https://','wss://')+'/api/kernels/'+kernel+'/channels?'+urlencode({'session_id':session,'token':token}),
              timeout=timeout,origin=base,header=['Authorization: token '+token])
        program='import subprocess,base64\np=subprocess.run('+repr([source.get('python','python3'),'-c',code,base64.b64encode(json.dumps(args).encode()).decode()])+',capture_output=True,timeout='+str(timeout-10)+')\nprint("MANGA_RESULT:"+str(p.returncode)+":"+base64.b64encode(p.stdout).decode())'
        ws.send(json.dumps({'header':{'msg_id':message,'username':'manga-sync','session':session,'msg_type':'execute_request','version':'5.3'},
             'parent_header':{},'metadata':{},'content':{'code':program,'silent':False,'store_history':False,'user_expressions':{},'allow_stdin':False,'stop_on_error':True}}))
        output=''; deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            event=json.loads(ws.recv())
            if event.get('parent_header',{}).get('msg_id')!=message:continue
            if event.get('msg_type')=='stream':output+=event['content']['text']
            if event.get('msg_type')=='error':raise RuntimeError('Jupyter collector execution failed')
            if event.get('msg_type')=='status' and event['content'].get('execution_state')=='idle':break
        marker=next((line for line in output.splitlines() if line.startswith('MANGA_RESULT:')),None)
        if marker is None:raise RuntimeError('Jupyter collector returned no result')
        _,status,payload=marker.split(':',2)
        if status!='0':raise RuntimeError('Pod collector command failed')
        return base64.b64decode(payload)
    finally:
        if ws:ws.close()
        request('/api/kernels/'+kernel,'DELETE')
