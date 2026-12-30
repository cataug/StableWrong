from __future__ import annotations
import itertools, math, os, gc
from collections import defaultdict
from .core import *

def compute(c,cfg,methods,offline=True,device="cuda"):
    items=item_map(c); by=defaultdict(set)
    for r in c.execute("SELECT t.item_id,r.answer FROM tasks t JOIN results r ON t.id=r.id WHERE r.status='valid'"):
        if not items[r["item_id"]].get("options"):by[r["item_id"]].add(norm(r["answer"]))
    for method in methods:
        if method not in ("nli","embedding"):raise ValueError(method)
        path=os.environ.get("SW_NLI" if method=="nli" else "SW_EMBEDDING",cfg["nli_model" if method=="nli" else "embedding_model"])
        lockmeta(c,"semantic_model:"+method,path)
        mock=meta(c,"mock")
        if not mock:
            import torch
            if method=="nli":
                from transformers import AutoTokenizer,AutoModelForSequenceClassification
                tok=AutoTokenizer.from_pretrained(path,local_files_only=offline)
                mdl=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=offline).to(device).eval()
                labels={int(k):str(v).lower() for k,v in mdl.config.id2label.items()}
                ids=[i for i,name in labels.items() if "entail" in name]
                if not ids:raise RuntimeError(f"No entailment label in {labels}; use an MNLI checkpoint with named labels.")
                ent=ids[0]
                def nli(pairs,q):
                    values=[]
                    for off in range(0,len(pairs),cfg["nli_batch_size"]):
                        block=pairs[off:off+cfg["nli_batch_size"]]
                        a=[f"Question: {q}\nAnswer: {x}" for x,y in block]
                        b=[f"Question: {q}\nAnswer: {y}" for x,y in block]
                        enc=tok(a,b,padding=True,truncation=True,max_length=512,return_tensors="pt").to(device)
                        with torch.inference_mode():v=mdl(**enc).logits.softmax(-1)[:,ent].cpu().tolist()
                        values.extend(v)
                    return values
            else:
                from sentence_transformers import SentenceTransformer
                mdl=SentenceTransformer(path,device=device,local_files_only=offline)
        for j,(iid,keys) in enumerate(sorted(by.items())):
            cached={(r["a"],r["b"]) for r in c.execute("SELECT a,b FROM semantic WHERE item_id=? AND method=?",(iid,method))}
            pair=[p for p in itertools.combinations(sorted(keys),2) if p not in cached]
            if not pair:continue
            if mock: scores=[jaccard(a,b) for a,b in pair]
            elif method=="nli":
                q=items[iid]["question"]
                vals=nli(pair+[(b,a) for a,b in pair],q)
                scores=[min(vals[k],vals[k+len(pair)]) for k in range(len(pair))]
            else:
                keys=sorted(set(x for p in pair for x in p))
                vectors=mdl.encode([items[iid]["question"]+" [SEP] "+x for x in keys],normalize_embeddings=True,batch_size=cfg["nli_batch_size"],show_progress_bar=False)
                ix={x:k for k,x in enumerate(keys)}
                scores=[float(vectors[ix[a]]@vectors[ix[b]]) for a,b in pair]
            with c:c.executemany("INSERT OR REPLACE INTO semantic VALUES (?,?,?,?,?)",[(iid,a,b,method,float(v)) for (a,b),v in zip(pair,scores)])
            if j%100==0:print(f"{method}: {j}/{len(by)} items",flush=True)
        if not mock:
            del mdl;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        print(f"Finished {method}",flush=True)
