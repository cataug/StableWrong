from __future__ import annotations
import copy, gc, os, time, random
from pathlib import Path
from collections import defaultdict
from .core import *

def resolve_model(cfg,name):
    for p in cfg["paths"][name]:
        p=os.path.expanduser(os.path.expandvars(p))
        if p.startswith("$"):continue
        if Path(p).is_dir():
            q=Path(p)
            if (q/"config.json").exists():return str(q.resolve())
            for s in sorted(q.glob("snapshots/*"),reverse=True):
                if (s/"config.json").exists():return str(s.resolve())
        if not p.startswith("/") and "/" in p:return p
    raise FileNotFoundError(f"No checkpoint for {name}; set its SW_* variable.")

def pin_model(path,offline):
    if Path(path).is_dir():return str(Path(path).resolve())
    from huggingface_hub import snapshot_download
    return str(Path(snapshot_download(repo_id=path,local_files_only=offline)).resolve())

class Engine:
    def __init__(self,path,cfg,offline=True):
        import torch
        from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
        self.torch=torch; self.cfg=cfg
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; use --mock only for pipeline testing.")
        self.device="cuda:0"
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=offline,trust_remote_code=False)
        self.tok.padding_side="left"
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        mc=AutoConfig.from_pretrained(path,local_files_only=offline,trust_remote_code=False)
        cls=AutoModelForCausalLM
        if mc.model_type=="gemma3":
            from transformers import AutoModelForImageTextToText
            cls=AutoModelForImageTextToText
        self.model=cls.from_pretrained(path,local_files_only=offline,trust_remote_code=False,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map={"":self.device}).eval()
        self.path=path
        self.qwen=mc.model_type=="qwen3"
        self.torch.backends.cuda.matmul.allow_tf32=True
    def formatted(self,s):
        kwargs={"enable_thinking":False} if self.qwen else {}
        return self.tok.apply_chat_template([{"role":"user","content":s}],tokenize=False,add_generation_prompt=True,**kwargs)
    def batch(self,prompts,temp,seed):
        t=self.torch
        texts=[self.formatted(s) for s in prompts]
        enc=self.tok(texts,add_special_tokens=False,return_attention_mask=True,padding=False)
        lens=[len(x) for x in enc["input_ids"]]
        good=[i for i,n in enumerate(lens) if n<=self.cfg["max_input_tokens"]]
        res=[dict(raw="",status="too_long",nll=None,token_entropy=None,input_tokens=n,output_tokens=0,seconds=0.) for n in lens]
        if not good:return res
        enc=self.tok.pad({"input_ids":[enc["input_ids"][i] for i in good],"attention_mask":[enc["attention_mask"][i] for i in good]},padding=True,return_tensors="pt").to(self.device)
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
        if out.logits is None:raise RuntimeError("This Transformers version did not return raw logits; upgrade Transformers.")
        eos=gen.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos]);special=set(self.tok.all_special_ids)
        for k,i in enumerate(good):
            ids=[]; nll=[]; ent=[]; ended=False
            for j,token in enumerate(tokens[k].tolist()):
                if token in eos:ended=True;break
                if token==self.tok.pad_token_id:ended=True;break
                ids.append(token)
                if token in special:continue
                logp=t.log_softmax(out.logits[j][k].float(),dim=-1)
                nll.append(float(-logp[token].item()));ent.append(float(-(logp.exp()*logp).nan_to_num().sum().item()))
            res[i]=dict(raw=self.tok.decode(ids,skip_special_tokens=True),status="ok" if ended or len(ids)<self.cfg["max_new_tokens"] else "length",
              nll=sum(nll)/len(nll) if nll else None,token_entropy=sum(ent)/len(ent) if ent else None,
              input_tokens=lens[i],output_tokens=len(ids),seconds=elapsed/len(good))
        del out,enc,tokens
        return res
    def close(self):
        del self.model;gc.collect();self.torch.cuda.empty_cache()

def mock_batch(rows,items,seed,verify=False):
    ans=[]
    for r in rows:
        i=items[r["item_id"]];n=int(i["source_id"]);m=seed_of(r["model"])%3
        if verify:
            raw="SUPPORTED" if r.get("mock_correct") else "CONTRADICTED"
        else:
            # Artificial stable-wrong, stable-correct and high-variance cases.
            correct=n%4 in (0,1) or (n%4==3 and (r["sample"]+m)%2==0)
            if r["condition"]=="evidence" and n%5==0:correct=True
            if i.get("options"):
                idx=i["correct_index"] if correct else (i["correct_index"]+1+(r["sample"]%2 if n%4==3 else 0))%len(i["options"])
                raw=chr(65+idx)
            else:raw=i["gold"][0] if correct else "wrong"+str(n if n%4==2 else n+r["sample"]+m)
        ans.append(dict(raw=raw,status="ok",nll=.15 if n%4!=3 else 1.8,token_entropy=.25 if n%4!=3 else 2.2,input_tokens=20,output_tokens=3,seconds=.001))
    return ans

def batches(rows,n):
    for i in range(0,len(rows),n):yield rows[i:i+n]

def save_generate(c,rows,results,items,sd):
    with c:
        for r,v in zip(rows,results):
            it=items[r["item_id"]]
            answer,status=parse(v["raw"],it.get("options"))
            if v["status"]!="ok":status=v["status"];answer=""
            em,f1=grade(answer,status,it)
            c.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",(r["id"],v["raw"],answer,status,em,f1,v["nll"],v["token_entropy"],v["input_tokens"],v["output_tokens"],v["seconds"],sd))

def execute(c,cfg,offline=True,only=None,limit=None):
    items=item_map(c);mock=meta(c,"mock")
    remaining=limit
    for model in cfg["models"]:
        if only and model!=only:continue
        engine=None
        try:
            groups=c.execute("SELECT DISTINCT kind,variant,temp FROM tasks WHERE model=? ORDER BY kind DESC,variant,temp",(model,)).fetchall()
            finished={r[0] for r in c.execute("SELECT id FROM results")}
            for kind,variant,temp in groups:
                rows=[dict(r) for r in c.execute("SELECT * FROM tasks WHERE model=? AND kind=? AND variant=? AND temp=? ORDER BY item_id,condition,sample",(model,kind,variant,temp))]
                for batch in batches(rows,cfg["batch_size"]):
                    if all(r["id"] in finished for r in batch):continue
                    if remaining is not None and remaining<=0:return
                    if not mock and engine is None:
                        path=pin_model(resolve_model(cfg,model),offline);lockmeta(c,"checkpoint:"+model,path)
                        engine=Engine(path,cfg,offline)
                    def run(b):
                        sd=seed_of(cfg.get("decode_seed",cfg["seed"]),"generation",[r["id"] for r in b])
                        try:
                            result=mock_batch(b,items,sd) if mock else engine.batch([prompt(items[r["item_id"]],r["condition"],r["variant"]) for r in b],temp,sd)
                        except RuntimeError as err:
                            if "out of memory" not in str(err).lower() or len(b)==1:raise
                            print(f"OOM: splitting batch of {len(b)}",flush=True)
                            result=None
                        if result is None:
                            gc.collect();engine.torch.cuda.empty_cache()
                            mid=len(b)//2;run(b[:mid]);run(b[mid:]);return
                        save_generate(c,b,result,items,sd)
                    run(batch)
                    if remaining is not None:remaining-=len(batch)
                    
            print(f"Completed {model}",flush=True)
        finally:
            if engine:engine.close()

def verify(c,cfg,offline=True,only=None):
    items=item_map(c);mock=meta(c,"mock")
    rows=[dict(r) for r in c.execute("""SELECT t.*,r.answer,r.em,r.status FROM tasks t JOIN results r ON t.id=r.id
        LEFT JOIN verification v ON v.id=t.id WHERE t.kind='target' AND r.status='valid' AND v.id IS NULL
        ORDER BY t.item_id,t.model,t.condition""")]
    by=defaultdict(list)
    for r in rows:
        it=items[r["item_id"]]
        if not it["context"] or it.get("options"):continue
        m=cfg["models"].index(r["model"])
        if len(cfg["models"])<2:raise RuntimeError("Verification needs a second model.")
        verifier=cfg["models"][(m+1)%len(cfg["models"])]
        r["target_model"]=r["model"];r["model"]=verifier;r["mock_correct"]=bool(r["em"])
        by[verifier].append(r)
    for model,rs in by.items():
        if only and model!=only:continue
        eng=None
        try:
            if not mock:
                path=pin_model(resolve_model(cfg,model),offline);lockmeta(c,"checkpoint:"+model,path)
                eng=Engine(path,cfg,offline)
            for batch in batches(rs,cfg["batch_size"]):
                sd=seed_of(cfg.get("decode_seed",cfg["seed"]),"verify",[r["id"] for r in batch])
                def run(b):
                    try:result=mock_batch(b,items,sd,True) if mock else eng.batch([verifier_prompt(items[r["item_id"]],r["answer"]) for r in b],0,sd)
                    except RuntimeError as err:
                        if "out of memory" not in str(err).lower() or len(b)==1:raise
                        result=None
                    if result is None:
                        gc.collect();eng.torch.cuda.empty_cache();mid=len(b)//2;run(b[:mid]);run(b[mid:]);return
                    with c:
                        for r,v in zip(b,result):
                            z=v["raw"].strip().upper().rstrip(".")
                            verdict=z if z in ("SUPPORTED","CONTRADICTED","UNKNOWN") and v["status"]=="ok" else "INVALID"
                            c.execute("INSERT OR REPLACE INTO verification VALUES (?,?,?,?,?,?,?,?)",(r["id"],model,v["raw"],verdict,v["input_tokens"],v["output_tokens"],v["seconds"],v["status"]))
                run(batch)
        finally:
            if eng:eng.close()
