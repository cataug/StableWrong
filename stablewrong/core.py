from __future__ import annotations
import hashlib, json, os, re, sqlite3, string, time, unicodedata
from pathlib import Path
from collections import Counter
import math

VERSION = "1.0.0"
def jd(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
def digest(x): return hashlib.sha256(jd(x).encode()).hexdigest()
def seed_of(*parts): return int(digest(parts)[:8],16)
def read_json(p): return json.loads(Path(p).read_text())
def write_json(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def norm(s):
    s=unicodedata.normalize("NFKC", str(s)).casefold().replace("’","'")
    # Preserve signs and decimal points between digits; avoid conflating 1.5 with 15.
    s=re.sub(r"(?<!\d)[.]|[.](?!\d)", " ", s)
    s=re.sub(r"[^\w\s.+%-]", " ", s)
    s=re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())
def token_f1(a,b):
    a=norm(a).split(); b=norm(b).split()
    if not a or not b: return float(a==b)
    n=sum((Counter(a)&Counter(b)).values())
    return 2*n/(len(a)+len(b))
def jaccard(a,b):
    a=set(norm(a).split()); b=set(norm(b).split())
    return len(a&b)/len(a|b) if a|b else 1.0
def parse(raw,options=None):
    raw=re.sub(r"<think>.*?</think>","",str(raw),flags=re.S|re.I).strip()
    if "<think>" in raw.lower(): return "", "invalid"
    raw=re.sub(r"^\s*(?:answer|final answer)\s*:\s*","",raw,flags=re.I).strip()
    if not raw:return "", "invalid"
    if re.match(r"^(?:unknown|i (?:don't|do not) know|cannot determine|not enough information|insufficient information|unanswerable)\s*[.!]?$",raw,re.I):
        return "", "abstain"
    lines=[x.strip() for x in raw.splitlines() if x.strip()]
    if len(lines)!=1:return "", "invalid"
    a=lines[0].strip().strip('"\x27`').strip()
    a=re.sub(r"^\*\*(.*?)\*\*$",r"\1",a).strip()
    if options:
        m=re.fullmatch(r"\(?([A-Z])\)?[.)]?(?:\s*[:\-]?\s*(.*))?",a,re.I)
        if m and m.group(1).upper() in string.ascii_uppercase[:len(options)]:
            idx=string.ascii_uppercase.index(m.group(1).upper())
            rest=(m.group(2) or "").strip()
            if not rest or norm(rest)==norm(options[idx]):return str(idx),"valid"
        matches=[i for i,o in enumerate(options) if norm(o)==norm(a)]
        if len(matches)==1:return str(matches[0]),"valid"
        return "", "invalid"
    if not norm(a) or len(a)>600: return "", "invalid"
    return a,"valid"
def grade(answer,status,item):
    if status!="valid":return 0,0.
    if item.get("options"):return int(answer==str(item["correct_index"])),float(answer==str(item["correct_index"]))
    gold=item["gold"]
    return int(any(norm(answer)==norm(g) for g in gold)),max(token_f1(answer,g) for g in gold)
def entropy(labels):
    if not labels:return float("nan")
    n=len(labels)
    return -sum((v/n)*math.log(v/n) for v in Counter(labels).values())
def cluster_complete(keys,equivalent):
    clusters=[]
    for k in sorted(set(keys)):
        for group in clusters:
            if all(equivalent(k,x) for x in group):
                group.append(k);break
        else:clusters.append([k])
    return {k:i for i,g in enumerate(clusters) for k in g}
def prompt(item,condition,variant):
    instructions={
      "direct":"Answer the question with only the short final answer.",
      "concise":"Provide a concise factual response, without explanation.",
      "fact":"Identify the factual answer requested below. Return just that answer."
    }
    out=instructions["direct" if variant.startswith("rewrite") else variant]+" If you cannot answer, output UNKNOWN.\n"
    if item.get("options"):out+="Return only the letter of the best option.\n"
    if condition=="evidence":
        out+="Use the following passage(s) as evidence; do not rely on outside knowledge.\nEVIDENCE:\n"+item["context"]+"\n"
    out+="QUESTION:\n"+(item["paraphrases"][variant] if variant.startswith("rewrite") else item["question"])+"\n"
    if item.get("options"):
        out+="\n".join(f"{string.ascii_uppercase[i]}. {v}" for i,v in enumerate(item["options"]))+"\n"
    return out+"ANSWER:"
def verifier_prompt(item,answer):
    # No gold labels or supporting-fact annotations; only source context.
    return ("Assess whether the proposed answer is supported by the evidence for the question. "
      "Output exactly SUPPORTED, CONTRADICTED, or UNKNOWN. UNKNOWN means the evidence is insufficient.\n"
      f"EVIDENCE:\n{item['context']}\nQUESTION:\n{item['question']}\nPROPOSED ANSWER:\n{answer}\nVERDICT:")
def connect(run):
    p=Path(run);p.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(p/"run.sqlite3",timeout=60)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL");c.execute("PRAGMA synchronous=NORMAL")
    c.executescript("""
      CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY,dataset TEXT,fold TEXT,body TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,item_id TEXT,model TEXT,condition TEXT,variant TEXT,temp REAL,sample INTEGER,kind TEXT);
      CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY,raw TEXT,answer TEXT,status TEXT,em INTEGER,f1 REAL,nll REAL,token_entropy REAL,input_tokens INTEGER,output_tokens INTEGER,seconds REAL,seed INTEGER);
      CREATE TABLE IF NOT EXISTS verification(id TEXT PRIMARY KEY,verifier TEXT,raw TEXT,verdict TEXT,input_tokens INTEGER,output_tokens INTEGER,seconds REAL,status TEXT);
      CREATE TABLE IF NOT EXISTS semantic(item_id TEXT,a TEXT,b TEXT,method TEXT,score REAL,PRIMARY KEY(item_id,a,b,method));
      CREATE INDEX IF NOT EXISTS tasks_model ON tasks(model,kind,variant,temp,item_id);
    """)
    return c
def meta(c,k,default=None):
    r=c.execute("SELECT v FROM meta WHERE k=?",(k,)).fetchone()
    return json.loads(r[0]) if r else default
def lockmeta(c,k,v):
    old=meta(c,k)
    if old is not None and old!=v:raise RuntimeError(f"Run metadata mismatch: {k}. Use a fresh run directory.")
    c.execute("INSERT OR IGNORE INTO meta VALUES (?,?)",(k,jd(v)));c.commit()
def load_config(path,profile):
    cfg=read_json(path); cfg.update(cfg["profiles"][profile]);cfg["profile"]=profile
    cfg.pop("profiles")
    assert cfg["samples"]>=2 and "direct" in cfg["prompts"]
    assert cfg["primary_temperature"] in cfg["temperatures"]
    return cfg
def item_map(c): return {r["id"]:json.loads(r["body"]) for r in c.execute("SELECT * FROM items")}
def create_plan(c,cfg,items,mock=False):
    lockmeta(c,"config",cfg);lockmeta(c,"version",VERSION);lockmeta(c,"mock",mock)
    lockmeta(c,"dataset_hash",digest(items))
    with c:
        for i in items:
            c.execute("INSERT OR IGNORE INTO items VALUES (?,?,?,?)",(i["id"],i["dataset"],i["fold"],jd(i)))
            for model in cfg["models"]:
                for cond in i["conditions"]:
                    groups=[("target","direct",0.,0)]+[("sample",p,float(t),s) for p in cfg["prompts"] for t in cfg["temperatures"] for s in range(cfg["samples"])]
                    for kind,p,t,s in groups:
                        k=digest([i["id"],model,cond,kind,p,t,s])
                        c.execute("INSERT OR IGNORE INTO tasks VALUES (?,?,?,?,?,?,?,?)",(k,i["id"],model,cond,p,t,s,kind))
def progress(c):
    return [dict(r) for r in c.execute("""SELECT t.model,t.kind,COUNT(*) total,
    SUM(CASE WHEN r.id IS NOT NULL THEN 1 ELSE 0 END) done,
    SUM(CASE WHEN r.status='too_long' THEN 1 ELSE 0 END) too_long,
    SUM(COALESCE(r.output_tokens,0)) tokens FROM tasks t LEFT JOIN results r ON r.id=t.id GROUP BY t.model,t.kind""")]
