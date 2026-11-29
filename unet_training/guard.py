"""Supervise setup/training and stop only this pod on exit or deadline."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def provider(stop=False):
    pod=os.environ["RUNPOD_POD_ID"]
    name="podStop" if stop else "pod"
    operation="mutation" if stop else "query"
    body={"query":f'{operation} {{ {name}(input: {{podId: {json.dumps(pod)}}}) {{ id desiredStatus }} }}'}
    req=urllib.request.Request("https://api.runpod.io/graphql",data=json.dumps(body).encode(),
        headers={"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"],"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=20) as response: result=json.load(response)
    value=result.get("data",{}).get(name,{})
    if result.get("errors") or value.get("id")!=pod: raise RuntimeError("Pod-scoped provider operation failed")
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True)
    p.add_argument("--deadline",required=True,type=float)
    p.add_argument("--patchgan-comparison",action="store_true")
    p.add_argument("--delivery-grace-seconds",type=int,default=0,choices=range(0,301))
    args=p.parse_args()
    config_path=Path(args.config).resolve();c=json.loads(config_path.read_text())
    root=config_path.parent; env=root/".venv"; source=Path(__file__).resolve().parent.parent
    def log(event,**fields):
        with (root/"supervisor.jsonl").open("a") as f:
            f.write(json.dumps({"time":time.time(),"event":event,**fields})+"\n");f.flush();os.fsync(f.fileno())
    if provider().get("desiredStatus")!="RUNNING":raise RuntimeError("Pod is not running")
    log("shutdown_preflight_passed",pod=os.environ["RUNPOD_POD_ID"],deadline=args.deadline)
    process=None
    def launch(command,limit):
        nonlocal process
        with (root/"training.log").open("a") as output:
            process=subprocess.Popen(command,cwd=source,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            try: return process.wait(timeout=max(1,limit-time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                return 124
            finally:process=None
    def interrupted(signum,frame):raise InterruptedError("Supervisor interrupted")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        if args.patchgan_comparison:
            from .compare_patchgan import validate_launch
            validate_launch(c, root/"run", args.deadline-120)
        if env.exists():raise RuntimeError("Environment already exists; refusing duplicate start")
        if launch([sys.executable,"-m","venv","--system-site-packages",str(env)],args.deadline-180):raise RuntimeError("venv failed")
        if launch([str(env/"bin/python"),"-m","pip","install","-r",str(source/"unet_training/requirements.txt")],args.deadline-180):
            raise RuntimeError("Dependency setup failed")
        module="unet_training.compare_patchgan" if args.patchgan_comparison else "unet_training.train"
        rc=launch([str(env/"bin/python"),"-m",module,"--config",str(config_path),
                   "--out",str(root/"run"),"--deadline",str(args.deadline-120)],args.deadline-60)
        log("process_exited",returncode=rc)
        receipt = root/"run.verified.json"
        if rc == 0 and args.patchgan_comparison and args.delivery_grace_seconds and receipt.is_file():
            checksum = json.loads(receipt.read_text())["sha256"]
            acknowledgment = root/"archive-delivered.sha256"
            until = min(time.time() + args.delivery_grace_seconds, args.deadline - 65)
            while time.time() < until:
                if acknowledgment.is_file() and acknowledgment.read_text().strip() == checksum:
                    log("archive_delivery_verified")
                    break
                time.sleep(min(5, max(0, until - time.time())))
    except BaseException as exc:
        log("supervisor_failure",error_type=type(exc).__name__)
        if process is not None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    finally:
        try: subprocess.run(["sync"],timeout=20)
        except Exception as exc: log("sync_failed",error_type=type(exc).__name__)
        for attempt in range(1,7):
            try:
                log("stop_requested",attempt=attempt)
                response=provider(stop=True)
                log("stop_accepted",status=response.get("desiredStatus"))
                if response.get("desiredStatus")=="EXITED":break
            except Exception as exc:log("stop_failed",error_type=type(exc).__name__)
            time.sleep(5)


if __name__=="__main__":main()
