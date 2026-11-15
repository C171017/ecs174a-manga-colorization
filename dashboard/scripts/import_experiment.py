#!/usr/bin/env python3
"""Push a complete immutable experiment snapshot. Does not train or rent hardware."""
import argparse, json, os, pathlib, sys, urllib.request, urllib.parse, urllib.error
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle', required=True, type=pathlib.Path)
args = parser.parse_args()
worker = 'https://ecs174.c171017.com'
legacy = 'https://ecs174a-manga-lab.c171017.chatgpt.site'
base = os.environ.get('MANGA_LAB_URL', worker).rstrip('/')
url = urllib.parse.urlparse(base)
local = url.hostname in ('localhost', '127.0.0.1')
if url.username or url.password or url.query or url.fragment or url.path not in ('', '/') or not (local or base in (worker, legacy)):
    sys.exit('Refusing to send data or credentials to an unrecognized origin.')
token = os.environ.get('MANGA_LAB_TOKEN')
if not local and not token: sys.exit('Set MANGA_LAB_TOKEN using the write token for the selected host.')
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): return None
opener = urllib.request.build_opener(NoRedirect)
def post(path, body, mime):
    headers = {'Content-Type':mime}
    if token and not local:
        header = 'OAI-Sites-Authorization' if base == legacy else 'Authorization'
        headers[header] = 'Bearer ' + token
    req = urllib.request.Request(base+path, data=body, headers=headers, method='POST')
    try:
        with opener.open(req, timeout=90) as r: return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f'Import failed ({e.code}): {e.read(3000).decode(errors="replace")}')
    except urllib.error.URLError as e: sys.exit(f'Connection failed: {e.reason}')
bundle = json.loads(args.bundle.read_text())
for run in bundle.get('runs', []):
    for sample in run.get('samples', []):
        for key in ('input','prediction','target'):
            ref = sample[key]
            if ref.startswith('https://') or ref.startswith('/api/assets?key='): continue
            path = pathlib.Path(ref)
            if not path.is_absolute(): path = args.bundle.parent/path
            body = path.read_bytes()
            if len(body) > 10_000_000: sys.exit(f'Image exceeds 10 MB: {path.name}')
            sample[key] = post('/api/assets', body, 'application/octet-stream')['url']
result = post('/api/import', json.dumps(bundle).encode(), 'application/json')
print('Saved experiment snapshot at',result['savedAt'])
