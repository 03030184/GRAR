# -*- coding: utf-8 -*-
"""Wait for the 8 GB GPU to be free, then resume the 100K generator.

No process is killed.  This only checks free GPU memory and starts the resumable
generator when there is enough room for the 6.4 GB base model.
"""
from __future__ import annotations
import os, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
LOG=HERE/"wait_gpu.log"

def free_mib():
    try:
        out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0

def log(msg):
    with LOG.open("a",encoding="utf-8") as f: f.write(time.strftime("%Y-%m-%d %H:%M:%S ")+msg+"\n")
    print(msg,flush=True)

def main():
    log("watcher started")
    good=0
    while True:
        f=free_mib()
        if f>=7300:
            good+=1
        else:
            good=0
        log(f"free_mib={f} consecutive={good}")
        if good>=3:
            log("enough GPU memory; starting generator")
            env=dict(os.environ); env["PYTHONIOENCODING"]="utf-8"
            with (HERE/"generate_100k.log").open("a",encoding="utf-8") as out:
                p=subprocess.Popen([sys.executable,"-u",str(HERE/"generate_100k.py"),"--per-query","125","--batch","4","--max-attempts","400"],cwd=str(HERE),stdout=out,stderr=subprocess.STDOUT,env=env)
                rc=p.wait()
            log(f"generator exited rc={rc}; will retry after 300s if incomplete")
            time.sleep(300)
            good=0
        else:
            time.sleep(30)

if __name__=="__main__": main()
