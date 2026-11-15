"""Independent backstop: stop this pod at the deadline or if its guard exits."""
import argparse
import json
from pathlib import Path
import os
import time
from .guard import provider


def identity(pid):
    try:
        parts=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return None if parts[0]=="Z" else parts[19]
    except FileNotFoundError:
        return None


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True)
    p.add_argument("--deadline",type=float,required=True);p.add_argument("--pid",type=int,required=True)
    a=p.parse_args();root=Path(a.root)
    born=identity(a.pid)
    def log(event,**fields):
        with (root/"watchdog.jsonl").open("a") as f:
            f.write(json.dumps({"time":time.time(),"event":event,**fields})+"\n");f.flush();os.fsync(f.fileno())
    provider()
    log("armed",supervisor_pid=a.pid,deadline=a.deadline)
    while time.time()<a.deadline and born is not None and identity(a.pid)==born:
        time.sleep(min(5,max(0,a.deadline-time.time())))
    log("triggered",reason="absolute_deadline" if time.time()>=a.deadline else "supervisor_exited")
    for attempt in range(1,7):
        try:
            result=provider(stop=True)
            log("stop_accepted",status=result.get("desiredStatus"))
            if result.get("desiredStatus")=="EXITED":return
        except Exception as exc:log("stop_failed",attempt=attempt,error_type=type(exc).__name__)
        time.sleep(5)


if __name__=="__main__":main()
