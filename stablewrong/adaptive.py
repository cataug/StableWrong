"""Adaptive, resumable GPU runner. Original evaluation protocol unchanged."""
import copy
import gc
import os
import time
from collections import defaultdict
from .core import item_map, meta, lockmeta, prompt, verifier_prompt, seed_of
from .generation import Engine as BaseEngine, pin_model, resolve_model, save_generate
from . import generation as original

class Engine(BaseEngine):
    # Vectorized, step-wise scoring. Keep the original answer/token filtering.
    def batch(self,prompts,temp,seed):
        t=self.torch
        texts=[self.formatted(s) for s in prompts]
        enc=self.tok(texts,add_special_tokens=False,return_attention_mask=True,padding=False)
        lens=[len(x) for x in enc["input_ids"]]
        good=[i for i,n in enumerate(lens) if n<=self.cfg["max_input_tokens"]]
        res=[dict(raw="",status="too_long",nll=None,token_entropy=None,
                  input_tokens=n,output_tokens=0,seconds=0.) for n in lens]
        if not good:return res
        enc=self.tok.pad({"input_ids":[enc["input_ids"][i] for i in good],
                          "attention_mask":[enc["attention_mask"][i] for i in good]},
                         padding=True,return_tensors="pt").to(self.device)
        t.manual_seed(seed);t.cuda.manual_seed_all(seed)
        gen=copy.deepcopy(self.model.generation_config)
        gen.do_sample=temp>0;gen.temperature=temp if temp>0 else 1.
        gen.top_p=self.cfg["top_p"] if temp>0 else 1.;gen.top_k=self.cfg["top_k"] if temp>0 else 0
        if hasattr(gen,"min_p"):gen.min_p=None
        gen.repetition_penalty=1.;gen.pad_token_id=self.tok.pad_token_id
        gen.max_new_tokens=self.cfg["max_new_tokens"]
        gen.return_dict_in_generate=True;gen.output_logits=True;gen.output_scores=False
        t.cuda.synchronize();start=time.perf_counter()
        with t.inference_mode():
            out=self.model.generate(**enc,generation_config=gen)
        t.cuda.synchronize();elapsed=time.perf_counter()-start
        tokens=out.sequences[:,enc["input_ids"].shape[1]:]
        if out.logits is None:raise RuntimeError("Transformers did not return raw logits")
        # Work one generation step at a time; don't stack the full B x T x vocab logits.
        with t.inference_mode():
            step_scores=[]
            for j,logits in enumerate(out.logits):
                logp=t.log_softmax(logits.float(),dim=-1)
                nll=-logp.gather(1,tokens[:,j,None]).squeeze(1)
                ent=-(logp.exp()*logp).nan_to_num().sum(dim=-1)
                step_scores.append(t.stack((nll,ent),dim=1))
            scores=t.stack(step_scores,dim=1).cpu().tolist() if step_scores else [[] for _ in good]
            token_rows=tokens.cpu().tolist()
        eos=gen.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos]);special=set(self.tok.all_special_ids)
        for k,i in enumerate(good):
            ids=[];nll=[];ent=[];ended=False
            for j,token in enumerate(token_rows[k]):
                if token in eos or token==self.tok.pad_token_id:ended=True;break
                ids.append(token)
                if token in special:continue
                nll.append(scores[k][j][0]);ent.append(scores[k][j][1])
            res[i]=dict(raw=self.tok.decode(ids,skip_special_tokens=True),
                        status="ok" if ended or len(ids)<self.cfg["max_new_tokens"] else "length",
                        nll=sum(nll)/len(nll) if nll else None,
                        token_entropy=sum(ent)/len(ent) if ent else None,
                        input_tokens=lens[i],output_tokens=len(ids),seconds=elapsed/len(good))
        del out,enc,tokens
        return res

class Controller:
    def __init__(self, engine, cfg, model, stage, total, completed=0):
        self.engine=engine
        self.t=engine.torch
        self.batch=max(1,int(os.environ.get("SW_INITIAL_BATCH",cfg["batch_size"])))
        self.cap=max(self.batch,int(os.environ.get("SW_MAX_BATCH","128")))
        self.reserve=int(float(os.environ.get("SW_RESERVE_GIB","3"))*1024**3)
        self.good=0
        self.cooldown=0
        self.model=model
        self.stage=stage
        self.total=total
        self.done=completed
        self.start=time.monotonic()
        self.start_done=completed
        self.last=0
        self.tokens=0
        self.ooms=0

    def process(self, rows, make_prompts, temperature, seed_fn, save):
        i=0
        while i<len(rows):
            n=min(self.batch,len(rows)-i)
            b=rows[i:i+n]
            self.t.cuda.reset_peak_memory_stats()
            failed=False
            try:
                values=self.engine.batch(make_prompts(b),temperature,seed_fn(b))
            except RuntimeError as err:
                if "out of memory" not in str(err).lower() or n==1:
                    raise
                failed=True
            if failed:
                self.ooms+=1
                self.batch=max(1,min(self.batch,n)//2)
                self.good=0
                self.cooldown=8
                gc.collect()
                self.t.cuda.empty_cache()
                print(f"[{self.model}/{self.stage}] OOM | {n} -> {self.batch}; retrying same rows",flush=True)
                continue

            # Commit only successful pending rows.
            save(b,values,seed_fn(b))
            i+=n
            self.done+=n
            self.tokens+=sum(v.get("output_tokens",0) or 0 for v in values)
            free,_=self.t.cuda.mem_get_info()
            reserved=self.t.cuda.memory_reserved()
            peak=self.t.cuda.max_memory_allocated()
            # Approximate spare capacity at the peak, including reusable allocator cache.
            spare=max(0,free+reserved-peak)
            if spare < self.reserve:
                self.batch=max(1,int(self.batch*0.75))
                self.good=0
                self.cooldown=5
            elif self.cooldown:
                self.cooldown-=1
            elif n==self.batch:
                self.good+=1
                if self.good>=3 and spare>self.reserve+2*1024**3:
                    self.batch=min(self.cap,max(self.batch+1,int(self.batch*1.5)))
                    self.good=0

            now=time.monotonic()
            if now-self.last>=10 or self.done==self.total:
                seconds=max(1e-6,now-self.start)
                rate=(self.done-self.start_done)*60/seconds
                eta=(self.total-self.done)/rate/60 if rate>0 else 0
                print(f"[{self.model}/{self.stage}] {self.done:,}/{self.total:,} "
                      f"({100*self.done/max(1,self.total):.2f}%) | "
                      f"B={n} next={self.batch} | {rate:.1f} rows/min | "
                      f"{self.tokens/seconds:.1f} tok/s | peak={peak/1024**3:.1f} GiB | "
                      f"free={free/1024**3:.1f} GiB | ETA={eta:.2f}h | OOM={self.ooms}",flush=True)
                self.last=now


def execute(c,cfg,offline=True,only=None,limit=None):
    if meta(c,"mock"):
        return original.execute(c,cfg,offline,only,limit)
    items=item_map(c)
    remaining=limit
    for model in cfg["models"]:
        if only and model!=only:
            continue
        total=c.execute("SELECT COUNT(*) FROM tasks WHERE model=?",(model,)).fetchone()[0]
        groups=c.execute("SELECT DISTINCT kind,variant,temp FROM tasks WHERE model=? ORDER BY kind DESC,variant,temp",(model,)).fetchall()
        pending=[]
        for kind,variant,temp in groups:
            rows=[dict(r) for r in c.execute("""
                SELECT t.* FROM tasks t LEFT JOIN results r ON t.id=r.id
                WHERE t.model=? AND t.kind=? AND t.variant=? AND t.temp=? AND r.id IS NULL
                ORDER BY t.item_id,t.condition,t.sample
                """,(model,kind,variant,temp))]
            if rows:
                pending.append((kind,variant,temp,rows))
        left=sum(len(x[3]) for x in pending)
        if not left:
            print(f"[{model}] already complete",flush=True)
            continue
        if remaining is not None and remaining<=0:
            return
        path=pin_model(resolve_model(cfg,model),offline)
        lockmeta(c,"checkpoint:"+model,path)
        engine=Engine(path,cfg,offline)
        ctrl=Controller(engine,cfg,model,"generate",total,total-left)
        try:
            for kind,variant,temp,rows in pending:
                if remaining is not None:
                    if remaining<=0: return
                    rows=rows[:remaining]
                def seed(b):
                    return seed_of(cfg.get("decode_seed",cfg["seed"]),"generation",[r["id"] for r in b])
                ctrl.process(rows,
                    lambda b:[prompt(items[r["item_id"]],r["condition"],r["variant"]) for r in b],
                    temp,seed,lambda b,v,sd:save_generate(c,b,v,items,sd))
                if remaining is not None:
                    remaining-=len(rows)
            print(f"[{model}] generation finished",flush=True)
        finally:
            engine.close()


def verify(c,cfg,offline=True,only=None):
    if meta(c,"mock"):
        return original.verify(c,cfg,offline,only)
    items=item_map(c)
    rows=[dict(r) for r in c.execute("""
        SELECT t.*,r.answer,r.em,r.status
        FROM tasks t JOIN results r ON r.id=t.id
        LEFT JOIN verification v ON v.id=t.id
        WHERE t.kind='target' AND r.status='valid' AND v.id IS NULL
        ORDER BY t.item_id,t.model,t.condition
        """)]
    by=defaultdict(list)
    for r in rows:
        it=items[r["item_id"]]
        if not it["context"] or it.get("options"):continue
        model=cfg["models"][(cfg["models"].index(r["model"])+1)%len(cfg["models"])]
        by[model].append(r)
    for model,rs in by.items():
        if only and model!=only:continue
        path=pin_model(resolve_model(cfg,model),offline)
        lockmeta(c,"checkpoint:"+model,path)
        engine=Engine(path,cfg,offline)
        ctrl=Controller(engine,cfg,model,"verify",len(rs))
        def seed(b):
            return seed_of(cfg.get("decode_seed",cfg["seed"]),"verify",[r["id"] for r in b])
        def save(b,values,sd):
            with c:
                for r,v in zip(b,values):
                    z=v["raw"].strip().upper().rstrip(".")
                    verdict=z if z in ("SUPPORTED","CONTRADICTED","UNKNOWN") and v["status"]=="ok" else "INVALID"
                    c.execute("INSERT OR REPLACE INTO verification VALUES (?,?,?,?,?,?,?,?)",
                              (r["id"],model,v["raw"],verdict,v["input_tokens"],v["output_tokens"],v["seconds"],v["status"]))
        try:
            ctrl.process(rs,lambda b:[verifier_prompt(items[r["item_id"]],r["answer"]) for r in b],0,seed,save)
        finally:
            engine.close()
