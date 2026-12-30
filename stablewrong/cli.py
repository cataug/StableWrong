from __future__ import annotations
import argparse, fcntl, os, sys, time, json
from pathlib import Path
from .core import *

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description="StableWrong reproducible experiment")
    p.add_argument("--run",default="runs/pilot")
    p.add_argument("--config",default=str(ROOT/"configs/experiment.json"))
    p.add_argument("--profile",choices=["smoke","quick","pilot","full"],default="pilot")
    p.add_argument("--online",action="store_true",help="Allow model/hub downloads (generation defaults to local-only).")
    p.add_argument("--mock",action="store_true",help="Synthetic test, never use as research results.")
    sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("prepare");q.add_argument("--local-data");q.add_argument("--dataset-offline",action="store_true");q.add_argument("--source-run");q.add_argument("--paraphrases")
    q=sub.add_parser("generate");q.add_argument("--model");q.add_argument("--limit",type=int)
    q=sub.add_parser("verify");q.add_argument("--model")
    q=sub.add_parser("semantic");q.add_argument("--methods",nargs="+",default=["nli","embedding"]);q.add_argument("--device",default="cuda")
    q=sub.add_parser("analyze");q.add_argument("--allow-partial",action="store_true")
    q=sub.add_parser("status");q.add_argument("--watch",type=float,default=0)
    q=sub.add_parser("export")
    a=p.parse_args()
    run=Path(a.run); c=connect(run)
    if a.cmd=="status":
        last=None;before=time.monotonic()
        while True:
            rows=progress(c);total=sum(r["total"] for r in rows);done=sum(r["done"] for r in rows)
            now=time.monotonic();speed=(done-last)/(now-before)*60 if last is not None and now>before else 0
            if a.watch:print("\033[2J\033[H",end="")
            print(f"STABLEWRONG | {run} | {'MOCK' if meta(c,'mock') else 'REAL'} | {time.strftime('%Y-%m-%d %H:%M:%S')}")
            eta=(total-done)/speed/60 if speed>0 else None
            print(f"TOTAL {done:,}/{total:,} | {100*done/max(1,total):.2f}% | {speed:.1f} generations/min | ETA {f'{eta:.2f} h' if eta is not None else '--'}")
            for r in rows:
                ratio=r["done"]/max(1,r["total"]);bar="█"*int(25*ratio)+"░"*(25-int(25*ratio))
                print(f"{r['model']:16s} {r['kind']:7s} {bar} {r['done']:7,d}/{r['total']:7,d} {100*ratio:6.2f}% | overflow {r['too_long']}")
            v=c.execute("SELECT COUNT(*) FROM verification").fetchone()[0];s=c.execute("SELECT method,COUNT(*) FROM semantic GROUP BY method").fetchall()
            print("Verification:",v," | Semantic cached pairs:",{x[0]:x[1] for x in s},flush=True)
            if not a.watch:break
            last=done;before=now;time.sleep(a.watch)
        return
    lock=open(run/".writer.lock","a")
    try:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Run already has an active writer. Monitor with status; do not start a duplicate.")
        if a.cmd=="prepare":
            cfg=load_config(a.config,a.profile)
            from .data import prepare
            if a.source_run:
                source=Path(a.source_run)
                items=read_json(source/"dataset_snapshot.json")
                source_cfg=read_json(source/"config_snapshot.json")
                if source_cfg["seed"]!=cfg["seed"]:raise RuntimeError("Source run seed differs.")
                if a.mock!=bool(meta(connect(source),"mock")):raise RuntimeError("Source run mock flag differs.")
            else:items=prepare(cfg,a.local_data,a.dataset_offline,a.mock)
            if a.paraphrases:
                from .data import apply_paraphrases
                items=apply_paraphrases(items,a.paraphrases,cfg)
            elif any(x.startswith("rewrite") for x in cfg["prompts"]):
                raise RuntimeError("Rewrite variants require --paraphrases approved.csv.")
            create_plan(c,cfg,items,a.mock)
            write_json(run/"config_snapshot.json",cfg);write_json(run/"dataset_snapshot.json",items)
            print("Planned",sum(r["total"] for r in progress(c)),"generations")
            return
        cfg=meta(c,"config")
        if cfg is None:raise RuntimeError("Run prepare first.")
        if a.cmd=="generate":
            if os.environ.get("SW_DYNAMIC_BATCH") == "1":
                from .adaptive import execute
            else:
                from .generation import execute
            execute(c,cfg,not a.online,a.model,a.limit)
        elif a.cmd=="verify":
            if os.environ.get("SW_DYNAMIC_BATCH") == "1":
                from .adaptive import verify
            else:
                from .generation import verify
            verify(c,cfg,not a.online,a.model)
        elif a.cmd=="semantic":
            from .semantic import compute
            compute(c,cfg,a.methods,not a.online,a.device)
        elif a.cmd=="analyze":
            from .analysis import analyze
            analyze(c,cfg,run/"report",a.allow_partial)
        elif a.cmd=="export":
            import csv
            for name in ("items","tasks","results","verification","semantic","meta"):
                cursor=c.execute(f"SELECT * FROM {name}")
                with open(run/(name+".csv"),"w",newline="") as f:
                    w=csv.writer(f);w.writerow([d[0] for d in cursor.description]);w.writerows(cursor)
            print("Raw exports:",run)
    finally:
        lock.close();c.close()

if __name__=="__main__":main()
