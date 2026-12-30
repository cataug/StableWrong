"""Generate candidate rewrites for human approval, never score or approve them automatically."""
import argparse,csv,os
from pathlib import Path
from stablewrong.core import read_json,seed_of
from stablewrong.generation import Engine,resolve_model,pin_model,batches
p=argparse.ArgumentParser()
p.add_argument("--source-run",required=True);p.add_argument("--out",required=True)
p.add_argument("--model",default="mistral_7b");p.add_argument("--limit",type=int)
p.add_argument("--count",type=int,default=2);p.add_argument("--online",action="store_true")
a=p.parse_args()
root=Path(a.source_run);cfg=read_json(root/"config_snapshot.json");items=read_json(root/"dataset_snapshot.json")
if a.limit:items=items[:a.limit]
eng=Engine(pin_model(resolve_model(cfg,a.model),not a.online),cfg,not a.online)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
done=set()
if out.exists():
    with out.open(newline="") as f:done={(r["item_id"],r["variant"]) for r in csv.DictReader(f)}
cols=["item_id","dataset","variant","question","paraphrase","approved","review_notes"]
try:
    with out.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols)
        if not done and out.stat().st_size==0:w.writeheader()
        for v in range(1,a.count+1):
            variant=f"rewrite{v}"
            for block in batches([i for i in items if (i["id"],variant) not in done],cfg["batch_size"]):
                prompts=["Rewrite the question in different words, keeping exactly the same referent, timeframe, requested fact, answer type and meaning. Do not answer it. Output the rewritten question only.\n"+i["question"] for i in block]
                ys=eng.batch(prompts,.7,seed_of(cfg["seed"],variant,[i["id"] for i in block]))
                for i,y in zip(block,ys):
                    w.writerow(dict(item_id=i["id"],dataset=i["dataset"],variant=variant,question=i["question"],paraphrase=y["raw"],approved="",review_notes=y["status"]))
                f.flush()
finally:eng.close()
