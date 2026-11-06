"""Bounded, failure-tolerant preview delivery grace period for the real trainer."""
import hashlib,json,time
from pathlib import Path

def wait_for_preview_delivery(out, deadline, max_seconds=75):
    out=Path(out)
    try:
        if json.loads((out/'result.json').read_text()).get('status')!='complete':return
        signature=hashlib.sha256((out/'result.json').read_bytes()+(out/'config.json').read_bytes()+(out/'best.pt').read_bytes()).hexdigest()
        stop=min(deadline-15,time.monotonic()+max_seconds)
        delivered=False
        while time.monotonic()<stop:
            ack=out/'.manga-preview-delivered.json'
            if ack.exists() and json.loads(ack.read_text()).get('signature')==signature:
                delivered=True;break
            time.sleep(1)
        (out/'preview-delivery.json').write_text(json.dumps({'delivered':delivered,'signature':signature,'retry_from_persistent_storage':not delivered})+'\n')
    except Exception:
        # Delivery cannot suppress checkpoint preservation or normal shutdown.
        pass
