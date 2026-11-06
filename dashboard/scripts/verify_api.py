"""Local integration checks. Writes only visibly labelled QA records to localhost."""
import urllib.request, urllib.error, json, copy, uuid, base64
base='http://127.0.0.1:5173'
def request(path, body=None, headers=None, raw=False):
    if body is not None and not raw: body=json.dumps(body).encode()
    req=urllib.request.Request(base+path,data=body,headers=headers or ({'Content-Type':'application/json'} if body is not None else {}))
    try:
        with urllib.request.urlopen(req) as r: return r.status, r.read()
    except urllib.error.HTTPError as e:return e.code,e.read()
def post(b, expected=200):
    status,body=request('/api/import',b);assert status==expected,(status,body);return body
status,body=request('/');assert status==200
status,body=request('/api/experiments');assert status==200;data=json.loads(body)
a={k:v for k,v in data['architectures'][0].items() if not k.startswith('_')}
assert len(a['nodes'])==7 and len(a['edges'])==6
assert sum(n.get('kernel',0)**2*(n.get('inChannels') or 0)*n['shape'][2] for n in a['nodes'])==2880
# Known IDs round-trip, and changes cannot overwrite history.
post({'schemaVersion':1,'architectures':[a]})
bad=copy.deepcopy(a);bad['name']='MUST NOT OVERWRITE';post({'schemaVersion':1,'architectures':[bad]},400)
uid='qa-'+uuid.uuid4().hex[:8]
v=copy.deepcopy(a);v.update(id=uid,name='LOCAL QA ONLY - not a real experiment',parentId=a['id'])
r={'id':uid+'-s1','runId':uid+'-run','architectureId':uid,'createdAt':'2026-11-02T05:00:00.000Z','status':'running','history':[{'step':0,'train':0.9},{'step':1,'train':0.5,'validation':0.6}],'notes':'Synthetic local API test only; not a real training result.'}
post({'schemaVersion':1,'architectures':[v],'runs':[r],'currentVersionId':uid})
status,body=request('/api/experiments');d=json.loads(body);assert d['currentVersionId']==uid
saved=next(x for x in d['architectures'] if x['id']==uid);assert len(saved['_hash'])==64
r2=copy.deepcopy(r);r2.update(id=uid+'-s2',previousSnapshotId=r['id']);r2['history'].append({'step':2,'train':0.4})
post({'schemaVersion':1,'runs':[r2]})
post({'schemaVersion':1,'runs':[dict(r,history=[])]},400)
post({'schemaVersion':1,'runs':[dict(r,id=uid+'-bad',architectureId='missing')]},400)
post({'schemaVersion':1,'runs':[dict(r,id=uid+'-completed',status='completed')]},400)
cycle=copy.deepcopy(v);cycle['id']=uid+'-cycle';cycle['edges'].append({'from':'output','to':'input','kind':'skip'})
post({'schemaVersion':1,'architectures':[cycle]},400)
# Transaction cannot save a valid architecture if another part of the import is invalid.
atomic=copy.deepcopy(v);atomic['id']=uid+'-atomic'
post({'schemaVersion':1,'architectures':[atomic],'runs':[dict(r,id=uid+'-missing',architectureId='missing')]},400)
status,body=request('/api/experiments');d=json.loads(body);assert not any(x['id']==atomic['id'] for x in d['architectures'])
assert len([x for x in d['runs'] if x['runId']==r['runId']])==2
status,_=request('/api/import',{'schemaVersion':1},headers={'Content-Type':'application/json','Origin':'https://evil.invalid'});assert status==403
png=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')
status,body=request('/api/assets',png,{'Content-Type':'image/png'},True);assert status==200,(status,body);asset=json.loads(body)
status,body=request(asset['url']);assert status==200 and body==png
status,_=request('/api/assets',b'not an image',{'Content-Type':'image/png'},True);assert status==400
post({'schemaVersion':1,'currentVersionId':a['id']})
status,_=request('/integration.md');assert status==200
print('PASS: page and guide, baseline, immutable version/run conflicts, linked run snapshots, cycle rejection, atomic validation, current pointer, CSRF origin rejection, R2 upload/read, invalid image rejection.')
