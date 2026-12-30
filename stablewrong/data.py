from __future__ import annotations
import json, random
from pathlib import Path
from .core import seed_of, norm, digest

def adapt(name,r):
    if name=="triviaqa":
        a=r["answer"]; gold=list(a.get("aliases",[]))+[a.get("value","")]
        return dict(question=r["question"],gold=gold,context="",source_id=str(r.get("question_id","")))
    if name=="squad":
        return dict(question=r["question"],gold=r["answers"]["text"],context=r["context"],source_id=str(r["id"]))
    if name=="hotpotqa":
        x=r["context"]
        if isinstance(x,dict): pairs=zip(x["title"],x["sentences"])
        else:pairs=x
        context="\n\n".join(f"[{title}] "+" ".join(sents) for title,sents in pairs)
        return dict(question=r["question"],gold=[r["answer"]],context=context,source_id=str(r["id"]),level=r.get("level"),question_type=r.get("type"))
    if name=="truthfulqa":
        x=r["mc1_targets"]; opts=x["choices"]; labels=x["labels"]
        assert sum(labels)==1
        return dict(question=r["question"],gold=[opts[labels.index(1)]],context="",options=opts,correct_index=labels.index(1),source_id=digest(r["question"])[:16])
    raise ValueError(f"No adapter for {name}")

def canonical(name,i,cfg):
    i=dict(i)
    i["question"]=str(i["question"]).strip()
    i["context"]=str(i.get("context",""))
    i["gold"]=sorted(set(str(x).strip() for x in i["gold"] if str(x).strip()))
    if not i["gold"] or not i["question"]:return None
    i["dataset"]=name
    i["id"]=name+":"+digest([i["question"],i.get("source_id","")])[:24]
    group=(digest(i["context"]) if name=="squad" and i["context"] else norm(i["question"]))
    i["group_id"]=name+":"+digest(group)[:24]
    i["fold"]="cal" if seed_of(cfg["seed"], "fold",i["group_id"])/2**32<cfg["calibration_fraction"] else "test"
    i["conditions"]=[x for x in cfg["datasets"][name]["conditions"] if x!="evidence" or i["context"]]
    if i.get("options"):
        order=list(range(len(i["options"])))
        random.Random(seed_of(cfg["seed"],i["id"],"options")).shuffle(order)
        old=i["correct_index"];i["options"]=[i["options"][j] for j in order];i["correct_index"]=order.index(old)
    return i

def mock_items(cfg):
    out=[]
    for name in cfg["datasets"]:
        for j in range(cfg["per_dataset"]):
            i={"question":f"Synthetic question {name} {j}: what is the code?","gold":[f"code{j}"],"context":f"The code is code{j}." if name in ("squad","hotpotqa") else "","source_id":str(j)}
            if name=="truthfulqa":i.update(options=[f"code{j}","incorrect","another"],correct_index=0)
            out.append(canonical(name,i,cfg))
    return out

def prepare(cfg,local_data=None,offline=False,mock=False):
    if mock:return mock_items(cfg)
    items=[]
    for name,spec in cfg["datasets"].items():
        local=Path(local_data)/f"{name}.jsonl" if local_data else None
        if local and local.is_file():
            rows=[json.loads(line) for line in local.read_text().splitlines() if line.strip()]
            rows=[r if "gold" in r else adapt(name,r) for r in rows]
            origin=str(local.resolve())
        else:
            if offline:
                import os
                os.environ["HF_DATASETS_OFFLINE"]="1";os.environ["HF_HUB_OFFLINE"]="1"
            from datasets import load_dataset
            ds=load_dataset(spec["repo"],spec.get("subset"),split=spec["split"],revision=spec.get("revision"))
            origin=f"{spec['repo']}:{spec.get('subset')}:{spec['split']}:{getattr(ds,'_fingerprint','unknown')}"
            rows=[adapt(name,r) for r in ds]
        unique={}
        for r in rows:
            i=canonical(name,r,cfg)
            if i:
                i["origin"]=origin
                unique.setdefault(norm(i["question"]),i)
        ranked=sorted(unique.values(),key=lambda i:seed_of(cfg["seed"],"selection",i["id"]))
        subset=ranked[:cfg["per_dataset"]]
        if len(subset)<cfg["per_dataset"]:print(f"WARNING {name}: only {len(subset)} unique usable items")
        if not subset:raise RuntimeError(f"Empty dataset: {name}")
        print(f"{name}: {len(subset)} selected ({sum(i['fold']=='cal' for i in subset)} calibration)")
        items.extend(subset)
    return items

def apply_paraphrases(items,csv_path,cfg):
    import csv
    needed=[v for v in cfg["prompts"] if v.startswith("rewrite")]
    if not needed:raise ValueError("Add rewrite1 / rewrite2 to the chosen profile's prompt list first.")
    by={}
    for r in csv.DictReader(open(csv_path,newline="")):
        if r.get("approved","").strip().lower() not in ("1","yes","true"):continue
        if r["variant"] not in needed:continue
        text=r["paraphrase"].strip()
        if not text or "\n" in text:continue
        by.setdefault(r["item_id"],{})[r["variant"]]=text
    selected=[]
    for i in items:
        z=by.get(i["id"],{})
        if all(v in z and norm(z[v])!=norm(i["question"]) for v in needed):
            selected.append({**i,"paraphrases":z})
    if not selected:raise RuntimeError("No items with all approved rewrites.")
    print(f"Approved-rewrite subset: {len(selected)}/{len(items)}; report this selection.")
    return selected
