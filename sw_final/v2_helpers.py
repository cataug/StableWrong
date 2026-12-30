#!/usr/bin/env python3
"""StableWrong V2: read-only analysis of a completed StableWrong Full run.
All statistical labels are EM proxies until independently adjudicated.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sqlite3, sys, time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

G = ["dataset","model","condition"]
BASE = ["exact_disagree","discrete_entropy","lexical_disagree","target_nll",
        "target_token_entropy","sample_nll","sample_token_entropy","invalid_rate",
        "nli_entropy","nli_disagree","embedding_entropy","embedding_disagree",
        "cross_disagree","cross_nli_disagree","cross_embedding_disagree","verification_risk"]
FULL = ["exact_disagree","discrete_entropy","target_nll","target_token_entropy","cross_disagree"]
LOCAL = ["exact_disagree","discrete_entropy","lexical_disagree","target_nll","target_token_entropy","invalid_rate"]
SEM = ["exact_disagree","nli_disagree","nli_entropy","target_nll","target_token_entropy","invalid_rate"]
FUSIONS = {"fusion_cross":FULL,"fusion_local":LOCAL,"fusion_semantic":SEM,
           "fusion_evidence":["exact_disagree","discrete_entropy","target_nll","target_token_entropy","verification_risk"]}
CORE = ["exact_disagree","discrete_entropy","target_nll","target_token_entropy","cross_disagree","fusion_cross"]
REFS = ["cross_disagree","cross_nli_disagree","target_nll","target_token_entropy","exact_disagree"]
SUBSETS = ["all_valid","stable_exact_08","stable_exact_10","stable_nli_08"]
METRICS = ["auroc","ap","aurc","risk_50","risk_80","risk_90"]
SEED=42

def log(s): print(time.strftime("%H:%M:%S")+" | "+str(s),flush=True)
def require(x,msg):
    if not x: raise RuntimeError(msg)
def seed(*parts): return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8],16)
def ratio(a,b): return float(a/b) if b else np.nan
def mean(x):
    a=np.asarray(x,float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan
def write(rows,out,name):
    f=out/name; tmp=f.with_suffix(f.suffix+".tmp")
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(tmp,index=False);tmp.replace(f)
    log(f"[TABLE] {name}: {len(d):,} rows")
    return d
def open_ro(path):
    c=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=60)
    c.row_factory=sqlite3.Row
    return c
def scope_subset(d,name):
    if name=="all_valid": return d
    if name=="stable_exact_08": return d[d.exact_agreement>=.8-1e-10]
    if name=="stable_exact_10": return d[d.exact_agreement>=1-1e-10]
    if name=="unstable_exact_08": return d[d.exact_agreement<.8-1e-10]
    if name=="stable_nli_08": return d[d.nli_disagree.notna()&(d.nli_disagree<=.2+1e-10)]
    raise ValueError(name)
def complete(d,cols): return d.loc[np.isfinite(d[cols].to_numpy(float)).all(axis=1)].copy()
def ece(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    if not len(y):return np.nan
    k=np.minimum((np.clip(p,0,1)*10).astype(int),9)
    return sum((k==i).mean()*abs(y[k==i].mean()-p[k==i].mean()) for i in range(10) if np.any(k==i))

class MetricPlan:
    """Tie-aware AUROC/AP/risk-coverage using integer bootstrap multiplicities."""
    def __init__(self,y,s):
        y=np.asarray(y,dtype=np.int64);s=np.asarray(s,float)
        if not len(y):self.y=y;self.order=np.array([],int);self.starts=self.order;return
        self.order=np.argsort(s,kind="stable")
        self.y=y[self.order]
        ss=s[self.order]
        self.starts=np.r_[0,np.flatnonzero(ss[1:]!=ss[:-1])+1]
    def calc(self,w=None):
        if not len(self.y):return dict(n=0,**{k:np.nan for k in METRICS})
        v=np.ones(len(self.y),dtype=np.int64) if w is None else np.asarray(w,dtype=np.int64)[self.order]
        n=np.add.reduceat(v,self.starts);p=np.add.reduceat(v*self.y,self.starts)
        valid=n>0;n=n[valid];p=p[valid]
        N=int(n.sum());P=int(p.sum());neg=n-p;Q=N-P
        if not N:return dict(n=0,**{k:np.nan for k in METRICS})
        auc=float(np.sum(p*(np.cumsum(neg)-neg*.5))/(P*Q)) if P and Q else np.nan
        ap=float(np.sum(p[::-1]*np.cumsum(p[::-1])/np.cumsum(n[::-1]))/P) if P and Q else np.nan
        expected=np.repeat(p/n,n)
        risk=np.cumsum(expected)/np.arange(1,N+1)
        return dict(n=N,error_rate=P/N,auroc=auc,ap=ap,aurc=float(risk.mean()),
                    **{f"risk_{int(c*100)}":float(risk[max(0,math.ceil(c*N)-1)]) for c in (.5,.8,.9)})
def metric(d,m):
    z=complete(d,[m]);o=MetricPlan(z.wrong,z[m]).calc()
    if len(z) and (m.startswith(("fusion","ablate","transfer","budgetprob","calibrated"))):
        q=z[m].to_numpy(float)
        if np.all((q>=0)&(q<=1)):o.update(brier=float(np.mean((z.wrong-q)**2)),ece=ece(z.wrong,q))
    return o
def fit(train,test,cols):
    a=complete(train,cols);b=complete(test,cols)
    p=pd.Series(np.nan,index=test.index,dtype=float)
    if len(a)<15 or a.wrong.nunique()<2 or not len(b):return p,len(a)
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=SEED))
    lr.fit(a[cols],a.wrong)
    p.loc[b.index]=lr.predict_proba(b[cols])[:,1]
    return p,len(a)
def macro(table,keys):
    if not len(table):return pd.DataFrame()
    metrics=[m for m in METRICS+["brier","ece","error_rate","mean_tokens","mean_calls"] if m in table]
    return table.groupby(keys,dropna=False).agg(cells=("n","size"),n_total=("n","sum"),
            **{m:(m,"mean") for m in metrics},
            **{m+"_cells":(m,"count") for m in metrics}).reset_index()
def load(root,run,allow_mock):
    p=run/"report"
    require((p/"question_scores_all.csv").exists(),"Run original analysis first; question_scores_all.csv missing")
    require((p/"test_predictions.csv").exists(),"test_predictions.csv missing")
    db=run/"run.sqlite3";require(db.exists(),"SQLite run missing")
    with open_ro(db) as c:
        total=c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        done=c.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        cfg=json.loads(c.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
        is_mock=json.loads(c.execute("SELECT v FROM meta WHERE k='mock'").fetchone()[0])
    require(total==done,f"Run incomplete {done}/{total}")
    require(not is_mock or allow_mock,"MOCK run; pass --allow-mock for software tests only")
    df=pd.read_csv(p/"question_scores_all.csv",low_memory=False,keep_default_na=False,na_values=[""])
    pred=pd.read_csv(p/"test_predictions.csv",low_memory=False,keep_default_na=False,na_values=[""])
    primary=f"direct@{cfg['primary_temperature']:g}"
    key=["item_id","model","condition","scope"]
    require(not df.duplicated(key).any(),"Duplicate score rows")
    require(not pred.duplicated(key).any(),"Duplicate prediction rows")
    require(set(pred.fold)=={"test"},"Predictions must be test only")
    require(set(pred.target_status)=={"valid"},"Predictions must be valid target only")
    require(set(df.group_id[df.fold=="cal"]).isdisjoint(set(df.group_id[df.fold=="test"])),"Calibration/test group leakage")
    require((df.correct+df.wrong).eq(1).all(),"Labels inconsistent")
    check=pred[key+["wrong","target_id"]].merge(df[key+["wrong","target_id","fold"]],on=key,suffixes=("_pred","_score"),validate="one_to_one")
    require(len(check)==len(pred) and (check.wrong_pred==check.wrong_score).all() and (check.target_id_pred==check.target_id_score).all() and (check.fold=="test").all(),"Prediction/source mismatch")
    df=df[df.target_status=="valid"].copy();pred=pred.copy()
    for col in BASE+list(FUSIONS):
        if col not in pred:pred[col]=np.nan
        if col not in df:df[col]=np.nan
    base=df[df.scope==primary].copy();t=pred[pred.scope==primary].copy()
    require(len(t)>0,"No primary test predictions")
    log(f"INPUT | {done:,}/{total:,} generations | {len(t):,} primary test targets | mock={is_mock}")
    return df,pred,base,t,cfg,primary,total,is_mock

def E13(t,out):
    log("E13 | stable-only and matched-cohort detection")
    rows=[];quadrants=[]
    methods=BASE+list(FUSIONS)
    for k,d in t.groupby(G):
        labels=dict(zip(G,k))
        for st in ("all_valid","stable_exact_08","stable_exact_10","unstable_exact_08","stable_nli_08"):
            z=scope_subset(d,st)
            common=complete(z,CORE)
            for cohort,zz,ms in [("available",z,methods),("common_core",common,CORE)]:
                for m in ms:
                    if m in zz and len(zz):rows.append({**labels,"subset":st,"cohort":cohort,"method":m,"population_n":len(z),**metric(zz,m)})
        for mode,col in [("exact","exact_agreement"),("nli","nli_disagree")]:
            z=complete(d,[col]);agreement=z[col] if mode=="exact" else 1-z[col]
            for th in (.6,.8,1.):
                s=agreement>=th-1e-10;w=z.wrong.astype(bool)
                quadrants.append({**labels,"agreement":mode,"threshold":th,"n":len(z),"stable_n":int(s.sum()),"wrong_n":int(w.sum()),
                    "stable_wrong_n":int((s&w).sum()),"stable_correct_n":int((s&~w).sum()),
                    "unstable_wrong_n":int((~s&w).sum()),"unstable_correct_n":int((~s&~w).sum()),
                    "wrong_given_stable":mean(w[s]),"stable_given_wrong":mean(s[w]),"stable_wrong_rate":mean(s&w)})
    r=write(rows,out,"E13_detection_by_stability.csv")
    write(macro(r,["subset","cohort","method"]),out,"E13_detection_macro.csv")
    q=write(quadrants,out,"E13_quadrants.csv")
    agg=q.groupby(["agreement","threshold"])[["n","stable_n","wrong_n","stable_wrong_n","stable_correct_n","unstable_wrong_n","unstable_correct_n"]].sum().reset_index()
    agg["wrong_given_stable"]=agg.stable_wrong_n/agg.stable_n
    agg["stable_given_wrong"]=agg.stable_wrong_n/agg.wrong_n
    agg["stable_wrong_rate"]=agg.stable_wrong_n/agg.n
    write(agg,out,"E13_quadrants_global.csv")

def _ci(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return (len(x),float(np.quantile(x,.025)),float(np.quantile(x,.975))) if len(x) else (0,np.nan,np.nan)
def _bootstrap_task(payload):
    t,subset,a,b,reps,sd=payload
    d=complete(scope_subset(t,subset),[a,b])
    # Each dataset is resampled by group_id; the same drawn multiplicities are
    # reused in all model/condition cells, preserving cross-model dependence.
    keys={ds:sorted(z.group_id.unique()) for ds,z in d.groupby("dataset")}
    lookup={ds:{k:i for i,k in enumerate(ks)} for ds,ks in keys.items()}
    plans=[]
    for k,z in d.groupby(G):
        if len(z)<5 or z.wrong.nunique()<2:continue
        ds=k[0];ix=np.asarray([lookup[ds][x] for x in z.group_id],int)
        pa=MetricPlan(z.wrong,z[a]);pb=MetricPlan(z.wrong,z[b])
        aa,bb=pa.calc(),pb.calc()
        plans.append((k,ix,pa,pb,np.array([aa[m]-bb[m] for m in ("auroc","ap","aurc")])))
    if not plans:return [],[]
    cell_values=np.full((reps,len(plans),3),np.nan)
    rng=np.random.default_rng(sd)
    for r in range(reps):
        counts={ds:np.bincount(rng.integers(len(ks),size=len(ks)),minlength=len(ks)) for ds,ks in keys.items() if len(ks)}
        for j,(k,ix,pa,pb,_) in enumerate(plans):
            w=counts[k[0]][ix];x=pa.calc(w);y=pb.calc(w)
            cell_values[r,j]=[x[m]-y[m] for m in ("auroc","ap","aurc")]
    common=dict(subset=subset,method=a,reference=b,reps_requested=reps)
    cells=[];mr=[]
    for j,(k,ix,pa,pb,point) in enumerate(plans):
        for h,m in enumerate(("auroc","ap","aurc")):
            n,lo,hi=_ci(cell_values[:,j,h])
            cells.append({**common,**dict(zip(G,k)),"metric":m,"n":len(ix),"delta":point[h],"bootstrap_n":n,"lo":lo,"hi":hi})
    for h,m in enumerate(("auroc","ap","aurc")):
        v=cell_values[:,:,h];ok=np.isfinite(v).all(axis=1)
        n,lo,hi=_ci(v[ok].mean(axis=1))
        mr.append({**common,"metric":m,"cells":len(plans),"n":sum(len(x[1]) for x in plans),
            "delta":float(np.mean([x[-1][h] for x in plans])),"bootstrap_n":n,"lo":lo,"hi":hi,
            "ci_excludes_zero":bool(n and (lo>0 or hi<0))})
    return cells,mr
def E14(t,out,reps,workers):
    log("E14 | matched cluster-bootstrap vs strongest baselines")
    use=["group_id"]+G+["wrong","exact_agreement","nli_disagree","fusion_cross"]+REFS
    d=t[list(dict.fromkeys(use))].copy()
    jobs=[(d,st,"fusion_cross",b,reps,seed(SEED,"E14",st,b)) for st in SUBSETS for b in REFS]
    rows=[];agg=[]
    cache=out/"_bootstrap_chunks";cache.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256(b"SW-V2-bootstrap-v1"+pd.util.hash_pandas_object(d,index=False).to_numpy().tobytes()).hexdigest()[:16]
    def path(j):return cache/(f"{fingerprint}_{j[1]}_{j[3]}_{reps}.json")
    def record(j,a,b):
        f=path(j);tmp=f.with_suffix(".tmp")
        tmp.write_text(json.dumps([a,b],default=lambda x:x.item()))
        tmp.replace(f)
        rows.extend(a);agg.extend(b)
    todo=[]
    for j in jobs:
        f=path(j)
        if f.exists():
            a,b=json.loads(f.read_text());rows+=a;agg+=b
            log(f"E14 CACHED | {j[1]} vs {j[3]}")
        else:todo.append(j)
    if workers==1:
        for i,j in enumerate(todo,1):
            a,b=_bootstrap_task(j);record(j,a,b);log(f"E14 {i}/{len(todo)} | {j[1]} vs {j[3]}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(_bootstrap_task,j):j for j in todo}
            for i,f in enumerate(as_completed(futures),1):
                a,b=f.result();j=futures[f];record(j,a,b);log(f"E14 {i}/{len(todo)} | {j[1]} vs {j[3]}")
    write(pd.DataFrame(rows).sort_values(["subset","reference"]+G+["metric"]) if rows else rows,out,"E14_bootstrap_cells.csv")
    write(pd.DataFrame(agg).sort_values(["subset","reference","metric"]) if agg else agg,out,"E14_bootstrap_macro.csv")

def E15(root,run,t,out,audit_n,labels_file=None):
    log("E15 | EM-label sensitivity and blinded human audit")
    rows=[]
    for k,d in t.groupby(G):
        for thr in (1.,.8,.5):
            # lenient token F1 is a diagnostic proxy, not human factuality.
            w=(d.wrong==1) if thr==1. else (d.f1<thr)
            s=d.exact_agreement>=.8-1e-10
            rows.append({**dict(zip(G,k)),"label_proxy":"exact_match" if thr==1. else f"f1_lt_{thr}",
                         "n":len(d),"wrong_n":int(w.sum()),"stable_n":int(s.sum()),
                         "stable_wrong_n":int((s&w).sum()),"stable_wrong_rate":mean(s&w),
                         "wrong_given_stable":mean(w[s]),"stable_given_wrong":mean(s[w])})
    write(rows,out,"E15_label_sensitivity.csv")
    with open_ro(run/"run.sqlite3") as c:
        items={r["id"]:json.loads(r["body"]) for r in c.execute("SELECT id,body FROM items")}
    tt=t.copy();tt["stable"]=tt.exact_agreement>=.8-1e-10
    keyrows=[];blind=[]
    for k,d in tt.groupby(G+["stable","wrong"]):
        N=len(d);n=min(audit_n,N)
        sample=d.sample(n=n,random_state=seed(SEED,"audit",k))
        for r in sample.itertuples():
            it=items[r.item_id];options=it.get("options") or []
            ans=str(r.target_answer)
            if options:
                # The parsed multiple-choice answer is normally stored as a zero-based index.
                try:
                    i=int(float(ans));ans=f"{chr(65+i)}. {options[i]}" if 0<=i<len(options) else ans
                except (ValueError,TypeError):pass
            aid=hashlib.sha256((str(r.target_id)+":SW-V2-audit").encode()).hexdigest()[:16]
            keyrows.append(dict(audit_id=aid,target_id=r.target_id,item_id=r.item_id,group_id=r.group_id,
                                dataset=r.dataset,model=r.model,condition=r.condition,stable=bool(r.stable),
                                automatic_wrong=int(r.wrong),population_n=N,sample_n=n,weight=N/n))
            blind.append(dict(audit_id=aid,question=it["question"],reference_answers=" | ".join(map(str,it["gold"])),
                options=" | ".join(f"{chr(65+i)}. {v}" for i,v in enumerate(options)),
                proposed_answer=ans,reference_context=it.get("context",""),
                annotator_1="",annotator_2="",adjudicated="",notes=""))
    key=pd.DataFrame(keyrows).sort_values("audit_id");sheet=pd.DataFrame(blind).sample(frac=1,random_state=SEED)
    bp=out/"E15_audit_blind.csv";kp=out/"E15_audit_key_PRIVATE.csv"
    if bp.exists():
        old=pd.read_csv(bp,dtype=str,keep_default_na=False)
        require(set(old.audit_id)==set(sheet.audit_id),"Existing audit has a different sample; use another --out, do not overwrite annotations")
        log(f"E15 preserving existing audit sheet ({len(old)} rows)")
    else:write(sheet,out,bp.name)
    write(key,out,kp.name)
    if labels_file is None:
        log("E15 HUMAN AUDIT NOT YET ADJUDICATED. Complete annotator_1/2 or adjudicated with correct, incorrect, uncertain.")
        return
    labels=pd.read_csv(labels_file,dtype=str,keep_default_na=False)
    require({"audit_id","annotator_1","annotator_2","adjudicated"}.issubset(labels.columns),"Use the provided blinded audit CSV columns")
    require(not labels.audit_id.duplicated().any(),"Duplicate audit IDs")
    require(set(labels.audit_id)==set(key.audit_id),"Label file must contain the complete audit sample")
    def final(r):
        allowed={"correct","incorrect"}
        a=r.get("annotator_1","").strip().lower();b=r.get("annotator_2","").strip().lower();j=r.get("adjudicated","").strip().lower()
        if j in allowed:return j
        if j=="uncertain":return "unresolved"
        return a if a==b and a in allowed else "unresolved"
    labels["resolved"]=labels.apply(final,axis=1)
    z=key.merge(labels[["audit_id","resolved"]],on="audit_id",validate="one_to_one")
    z["human_wrong"]=z.resolved.map({"correct":0,"incorrect":1})
    write(z,out,"E15_audit_joined.csv")
    result=[]
    for name,d in [("all",z)]+[(k,v) for k,v in z.groupby("model")]:
        n=len(d);q=d[d.human_wrong.notna()];w=q.weight;s=q.stable.astype(float);wrong=q.human_wrong
        result.append(dict(group=name,n_sampled=n,n_resolved=len(q),complete=bool(len(q)==n),estimated_population=d.weight.sum(),
            resolved_weight=w.sum(),weighted_wrong_rate=ratio((w*wrong).sum(),w.sum()),
            weighted_stable_wrong_rate=ratio((w*s*wrong).sum(),w.sum()),
            weighted_wrong_given_stable=ratio((w*s*wrong).sum(),(w*s).sum()),
            weighted_stable_given_wrong=ratio((w*s*wrong).sum(),(w*wrong).sum()),
            weighted_em_human_disagreement=ratio((w*(q.automatic_wrong!=wrong)).sum(),w.sum()),
            interpretation="design-weighted sample estimate" if len(q)==n else "INCOMPLETE: resolved subset only, not a population estimate"))
    write(result,out,"E15_audit_weighted.csv")
    both=labels[labels.annotator_1.str.lower().isin(["correct","incorrect"])&labels.annotator_2.str.lower().isin(["correct","incorrect"])].copy()
    if len(both):
        from sklearn.metrics import cohen_kappa_score
        a1=both.annotator_1.str.lower();a2=both.annotator_2.str.lower()
        write([dict(n_double_labeled=len(both),agreement=float((a1==a2).mean()),cohen_kappa=float(cohen_kappa_score(a1,a2)))],out,"E15_audit_reliability.csv")

def E16(base,out):
    log("E16 | component ablation, same complete-case cohorts")
    sets={"fusion_cross":FULL,"ablate_no_cross":[x for x in FULL if x!="cross_disagree"],
          "ablate_no_likelihood":[x for x in FULL if x not in ("target_nll","target_token_entropy")],
          "ablate_no_sampling":[x for x in FULL if x not in ("exact_disagree","discrete_entropy")],
          "calibrated_cross_only":["cross_disagree"],"calibrated_nll_only":["target_nll"],
          "calibrated_sampling_only":["exact_disagree","discrete_entropy"]}
    sets.update({"ablate_no_"+x:[v for v in FULL if v!=x] for x in FULL})
    rows=[]
    for k,d in base.groupby(G):
        train=complete(d[d.fold=="cal"],FULL);test=complete(d[d.fold=="test"],FULL)
        test=test.copy()
        for m,cols in sets.items():
            test[m],ncal=fit(train,test,cols)
            for st in ("all_valid","stable_exact_08","stable_nli_08"):
                z=scope_subset(test,st)
                rows.append({**dict(zip(G,k)),"subset":st,"method":m,"n_cal":ncal,"features":"|".join(cols),**metric(z,m)})
        for m in ("cross_disagree","target_nll","exact_disagree"):
            for st in ("all_valid","stable_exact_08","stable_nli_08"):
                rows.append({**dict(zip(G,k)),"subset":st,"method":m,"n_cal":0,"features":m,**metric(scope_subset(test,st),m)})
    r=write(rows,out,"E16_ablation_cells.csv")
    write(macro(r,["subset","method"]),out,"E16_ablation_macro.csv")

def E17(base,out):
    log("E17 | leave-one-dataset-out, Fusion Cross included")
    sets={"fusion_cross":FULL,"fusion_local":LOCAL,"cross_disagree":["cross_disagree"],"target_nll":["target_nll"],
          "exact_disagree":["exact_disagree"]}
    req=list(dict.fromkeys(FULL+LOCAL))
    rows=[]
    for k,test0 in base[base.fold=="test"].groupby(G):
        ds,model,cond=k
        # Same complete-case test rows and source calibration rows for all methods.
        test=complete(test0,req)
        source=complete(base[(base.fold=="cal")&(base.dataset!=ds)&(base.model==model)&(base.condition==cond)],req)
        local=complete(base[(base.fold=="cal")&(base.dataset==ds)&(base.model==model)&(base.condition==cond)],req)
        require(set(source.group_id).isdisjoint(test.group_id),"LODO leakage")
        require(set(local.group_id).isdisjoint(test.group_id),"Local calibration leakage")
        if not len(test):continue
        for protocol,train in [("leave_dataset_out",source),("in_dataset",local)]:
            for m,cols in sets.items():
                tmp=test.copy();tmp["transfer_prob"],ncal=fit(train,tmp,cols)
                for st in ("all_valid","stable_exact_08"):
                    z=scope_subset(tmp,st)
                    rows.append({**dict(zip(G,k)),"protocol":protocol,"subset":st,"method":m,
                        "source_datasets":"|".join(sorted(train.dataset.unique())),"n_cal":ncal,**metric(z,"transfer_prob")})
    r=write(rows,out,"E17_transfer_cells.csv")
    write(macro(r,["protocol","subset","method"]),out,"E17_transfer_macro.csv")

def E18(df,pred,primary,out):
    log("E18 | matched inference budgets and token/call proxy")
    budgets=sorted([s for s in df.scope.unique() if str(s).startswith("budget_")],key=lambda s:int(s.split("_")[-1]))
    rows=[]
    for k,d in df.groupby(G):
        if not budgets:continue
        testkeys=None
        calkeys=None
        for sc in budgets:
            z=complete(d[d.scope==sc],FULL)
            a=set(z[z.fold=="test"].target_id);b=set(z[z.fold=="cal"].target_id)
            testkeys=a if testkeys is None else testkeys&a
            calkeys=b if calkeys is None else calkeys&b
        if not testkeys:continue
        for sc in budgets:
            z=complete(d[d.scope==sc],FULL)
            test=z[(z.fold=="test")&z.target_id.isin(testkeys)].copy()
            cal=z[(z.fold=="cal")&z.target_id.isin(calkeys)]
            n=int(sc.split("_")[-1])
            test["budgetprob_cross"],ncal=fit(cal,test,FULL)
            test["budgetprob_local"],nl=fit(cal,test,[x for x in FULL if x!="cross_disagree"])
            cross_calls=max(0,df.model.nunique()-1)
            for m,tokens,calls,nc in [
                ("target_nll",test.greedy_tokens,1,0),
                ("cross_disagree",test.greedy_tokens+test.cross_tokens,1+cross_calls,0),
                ("exact_disagree",test.greedy_tokens+test.sample_tokens,1+n,0),
                ("discrete_entropy",test.greedy_tokens+test.sample_tokens,1+n,0),
                ("budgetprob_local",test.greedy_tokens+test.sample_tokens,1+n,nl),
                ("budgetprob_cross",test.greedy_tokens+test.sample_tokens+test.cross_tokens,1+n+cross_calls,ncal)]:
                z=complete(test,[m])
                rows.append({**dict(zip(G,k)),"scope":sc,"samples":n,"method":m,"n_cal":nc,
                             "mean_tokens":mean(tokens.loc[z.index]),"mean_calls":float(calls),**metric(z,m)})
    r=write(rows,out,"E18_budget_cells.csv")
    write(macro(r,["samples","method"]),out,"E18_budget_macro.csv")
    # Full V1 cost data, re-exported without modifications in this separate directory.
    log("E18 costs count prompt + output tokens and LLM calls, not elapsed time or FLOPs")

def E18_policy(df,out):
    log("E18b | calibration-selected policies at common token budgets")
    budgets=sorted([s for s in df.scope.unique() if str(s).startswith("budget_")],key=lambda s:int(s.split("_")[-1]))
    rows=[]
    for k,d in df.groupby(G):
        if not budgets:continue
        common={}
        for fold in ("cal","test"):
            ids=None
            for sc in budgets:
                z=complete(d[(d.scope==sc)&(d.fold==fold)],FULL)
                ids=set(z.target_id) if ids is None else ids&set(z.target_id)
            common[fold]=ids or set()
        if not common["cal"] or not common["test"]:continue
        first=d[(d.scope==budgets[0])&d.target_id.isin(common["cal"])]
        groups=sorted(first.group_id.unique())
        rng=np.random.default_rng(seed(SEED,"budget_selection",k));rng.shuffle(groups)
        select_groups=set(groups[:max(1,len(groups)//3)])
        candidates=[]
        def specs(sc):
            n=int(sc.split("_")[-1]);c=max(0,df.model.nunique()-1)
            return [("target_nll",["target_nll"],"greedy",False,1),
                    ("cross_disagree",["cross_disagree"],"cross",True,1+c),
                    ("exact_disagree",["exact_disagree"],"sample",False,1+n),
                    ("discrete_entropy",["discrete_entropy"],"sample",False,1+n),
                    ("fusion_local_budget",[x for x in FULL if x!="cross_disagree"],"sample",False,1+n),
                    ("fusion_cross_budget",FULL,"sample_cross",True,1+n+c)]
        def token(z,typ):
            return z.greedy_tokens+(z.sample_tokens if typ in ("sample","sample_cross") else 0)+(z.cross_tokens if typ in ("cross","sample_cross") else 0)
        for sc in budgets:
            z=complete(d[d.scope==sc],FULL)
            cal=z[(z.fold=="cal")&z.target_id.isin(common["cal"])]
            tr=cal[~cal.group_id.isin(select_groups)]
            va=cal[cal.group_id.isin(select_groups)].copy()
            te=z[(z.fold=="test")&z.target_id.isin(common["test"])].copy()
            if len(va)<5 or va.wrong.nunique()<2 or len(tr)<15 or tr.wrong.nunique()<2 or not len(te):continue
            for m,cols,typ,iscross,calls in specs(sc):
                if m.startswith("fusion"):
                    va=va.copy();va["selection_score"],_=fit(tr,va,cols)
                else:va=va.assign(selection_score=va[m])
                v=complete(va,["selection_score"])
                auc=metric(v,"selection_score").get("auroc",np.nan)
                if not np.isfinite(auc):continue
                cr=ratio(token(v,typ).mean(),v.greedy_tokens.mean())
                candidates.append(dict(m=m,sc=sc,cols=cols,typ=typ,iscross=iscross,calls=calls,
                                       score=auc,cost=cr,cal=cal,test=te,n_selection=len(v),n_fit=len(tr)))
        for cap in (1.,2.,3.,4.,6.,8.):
            for policy in ("local_only","cross_allowed"):
                options=[x for x in candidates if x["cost"]<=cap+1e-10 and (policy=="cross_allowed" or not x["iscross"])]
                if not options:continue
                best=sorted(options,key=lambda x:(-x["score"],x["cost"],x["m"],x["sc"]))[0]
                z=best["test"].copy();m=best["m"]
                if m.startswith("fusion"):z["budgetprob_selected"],ncal=fit(best["cal"],z,best["cols"])
                else:z["budgetprob_selected"]=z[m];ncal=0
                zz=complete(z,["budgetprob_selected"])
                cost_test=ratio(token(zz,best["typ"]).mean(),zz.greedy_tokens.mean())
                q=metric(zz,"budgetprob_selected")
                # Raw scores are not calibrated probabilities; suppress calibration metrics for them.
                if not m.startswith("fusion"):q.pop("brier",None);q.pop("ece",None)
                rows.append({**dict(zip(G,k)),"budget_x_greedy":cap,"policy":policy,"chosen_method":m,"chosen_scope":best["sc"],
                             "cal_selection_auroc":best["score"],"n_selection":best["n_selection"],"n_fit_selection":best["n_fit"],
                             "n_cal_refit":ncal,"cal_cost_x":best["cost"],"test_cost_x":cost_test,"test_budget_exceeded":bool(cost_test>cap+1e-10),
                             "mean_tokens":mean(token(zz,best["typ"])),"mean_calls":best["calls"],**q})
    r=write(rows,out,"E18_budget_policy_cells.csv")
    write(macro(r,["budget_x_greedy","policy"]),out,"E18_budget_policy_macro.csv")
    log("E18b budget is average-token envelope on calibration; realized test cost and violations reported separately")
    if not len(r):log("E18b no eligible calibration split (insufficient valid training/selection cases).")

def E19(pred,primary,out):
    log("E19 | prompt/temperature sensitivity on matched valid target IDs")
    scopes=sorted([s for s in pred.scope.unique() if "@" in str(s)])
    rows=[];q=[]
    for k,d in pred.groupby(G):
        ids=None
        for sc in scopes:
            z=complete(d[d.scope==sc],CORE)
            ids=set(z.target_id) if ids is None else ids&set(z.target_id)
        if not ids:continue
        for sc in scopes:
            z=complete(d[(d.scope==sc)&d.target_id.isin(ids)],CORE)
            s=z.exact_agreement>=.8-1e-10;w=z.wrong.astype(bool)
            q.append({**dict(zip(G,k)),"scope":sc,"n":len(z),"stable_rate":mean(s),"stable_wrong_rate":mean(s&w),"wrong_given_stable":mean(w[s])})
            for m in CORE:rows.append({**dict(zip(G,k)),"scope":sc,"method":m,**metric(z,m)})
    r=write(rows,out,"E19_scope_metrics.csv")
    write(macro(r,["scope","method"]),out,"E19_scope_macro.csv")
    write(q,out,"E19_scope_stability.csv")

def E20(run,out):
    log("E20 | full denominators, refusal/format/length and coverage")
    with open_ro(run/"run.sqlite3") as c:
        q=pd.read_sql_query("""SELECT i.dataset,i.fold,t.model,t.condition,t.kind,r.status,r.em,r.f1,
                         t.variant,t.temp FROM tasks t JOIN results r ON r.id=t.id JOIN items i ON i.id=t.item_id""",c)
    rows=[]
    for k,d in q.groupby(G+["fold","kind"]):
        s=d.status;v=s.eq("valid");n=len(d)
        row={**dict(zip(G+["fold","kind"],k)),"n":n,"valid_n":int(v.sum()),"valid_rate":mean(v),
             "em_all":mean(d.em),"em_valid":mean(d.loc[v,"em"]),"f1_valid":mean(d.loc[v,"f1"])}
        for st in ("abstain","invalid","length","too_long"):
            row[st+"_n"]=int(s.eq(st).sum());row[st+"_rate"]=mean(s.eq(st))
        rows.append(row)
    write(rows,out,"E20_status_coverage.csv")
    p=q[(q.fold=="test")&(q.kind=="sample")]
    counts=p.groupby(G+["variant","temp","status"]).size().rename("n").reset_index()
    write(counts,out,"E20_sample_status_scope.csv")

def E21(t,out):
    log("E21 | cross-family shared-error mechanisms")
    rows=[]
    for k,d in t.groupby(["dataset","condition"]):
        for iid,z in d.groupby("item_id"):
            if z.model.nunique()!=t.model.nunique():continue
            s=z.exact_agreement>=.8-1e-10
            # cross_disagree=0 means every other target has the same normalized answer, according to V1.
            unanimous=bool(z.cross_disagree.notna().all() and z.cross_disagree.eq(0).all())
            w=z.wrong.astype(bool)
            rows.append(dict(dataset=k[0],condition=k[1],item_id=iid,n_models=len(z),unanimous=unanimous,
                             all_stable=bool(s.all()),all_wrong=bool(w.all()),any_wrong=bool(w.any()),
                             all_correct=bool((~w).all()),n_wrong=int(w.sum()),n_stable=int(s.sum())))
    a=write(rows,out,"E21_shared_error_items.csv")
    if len(a):
        sums=[]
        for k,d in a.groupby(["dataset","condition","unanimous","all_stable"]):
            sums.append({**dict(zip(["dataset","condition","unanimous","all_stable"],k)),"n_questions":len(d),
                         "all_wrong_rate":mean(d.all_wrong),"any_wrong_rate":mean(d.any_wrong),"mean_n_wrong":mean(d.n_wrong)})
        write(sums,out,"E21_shared_error_summary.csv")

def E22(t,out,reps):
    log("E22 | paired evidence transitions + clustered bootstrap")
    a=t[t.condition=="closed"];b=t[t.condition=="evidence"]
    d=a.merge(b,on=["item_id","model","dataset","group_id"],suffixes=("_closed","_evidence"),validate="one_to_one")
    if not len(d):log("E22 no matched closed/evidence targets");return
    d["sw_closed"]=(d.wrong_closed==1)&(d.exact_agreement_closed>=.8-1e-10)
    d["sw_evidence"]=(d.wrong_evidence==1)&(d.exact_agreement_evidence>=.8-1e-10)
    rng=np.random.default_rng(seed(SEED,"E22"))
    rows=[]
    for k,z in [(("ALL","ALL"),d)]+list(d.groupby(["dataset","model"])):
        changes=np.column_stack([z.wrong_evidence-z.wrong_closed,z.sw_evidence.astype(int)-z.sw_closed.astype(int)])
        # Cluster-resample questions, stratified by dataset (all models stay linked).
        zr=z.reset_index(drop=True)
        groups=[[g.index.to_numpy() for _,g in cc.groupby("group_id")] for _,cc in zr.groupby("dataset")]
        draws=[]
        for _ in range(reps):
            ix=np.concatenate([g[j] for g in groups for j in rng.integers(len(g),size=len(g))])
            draws.append(changes[ix].mean(axis=0))
        draws=np.asarray(draws);ci=np.quantile(draws,[.025,.975],axis=0)
        rows.append(dict(dataset=k[0],model=k[1],n_pairs=len(z),
            closed_error=mean(z.wrong_closed),evidence_error=mean(z.wrong_evidence),
            fixed=int(((z.wrong_closed==1)&(z.wrong_evidence==0)).sum()),
            broken=int(((z.wrong_closed==0)&(z.wrong_evidence==1)).sum()),
            closed_sw=mean(z.sw_closed),evidence_sw=mean(z.sw_evidence),
            error_delta=mean(changes[:,0]),error_delta_lo=ci[0,0],error_delta_hi=ci[1,0],
            sw_delta=mean(changes[:,1]),sw_delta_lo=ci[0,1],sw_delta_hi=ci[1,1]))
    write(rows,out,"E22_evidence_paired.csv")

def plot(out,figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True,exist_ok=True)
    cream="#FAF8F2";panel="#F3F0E7"
    plt.rcParams.update({"figure.facecolor":cream,"axes.facecolor":panel,"savefig.facecolor":cream,
        "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black","font.size":11,
        "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    cmap=plt.get_cmap("viridis")
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+".pdf"),bbox_inches="tight")
        fig.savefig(figdir/(name+".png"),dpi=220,bbox_inches="tight");plt.close(fig);log(f"[FIG] {name}")
    def read(name):
        p=out/name;return pd.read_csv(p) if p.exists() and p.stat().st_size>1 else pd.DataFrame()
    d=read("E13_detection_macro.csv")
    if len(d):
        d=d[(d.cohort=="common_core")&d.method.isin(CORE)&d.subset.isin(["all_valid","stable_exact_08"])]
        p=d.pivot(index="method",columns="subset",values="auroc").reindex(CORE).dropna(how="all")
        if len(p):
            fig,ax=plt.subplots(figsize=(8,4.4));ys=np.arange(len(p))
            a=p.get("all_valid",pd.Series(np.nan,index=p.index));b=p.get("stable_exact_08",pd.Series(np.nan,index=p.index))
            for i,(x,y) in enumerate(zip(a,b)):
                if np.isfinite(x) and np.isfinite(y):ax.plot([x,y],[i,i],color="#8c8c8c",lw=2,zorder=1)
                if np.isfinite(x):ax.scatter(x,i,color=cmap(.75),s=70,zorder=2)
                if np.isfinite(y):ax.scatter(y,i,color=cmap(.2),s=70,zorder=2)
            ax.scatter([],[],color=cmap(.75),label="All valid");ax.scatter([],[],color=cmap(.2),label="Stable only")
            ax.axvline(.5,ls="--",color="black",alpha=.4);ax.set_yticks(ys,p.index.str.replace("_"," "))
            ax.invert_yaxis();ax.set_xlabel("Macro AUROC (common cohort)");ax.legend(frameon=False);save(fig,"V2_01_stable_detection")
    d=read("E14_bootstrap_macro.csv")
    if len(d):
        d=d[(d.metric=="auroc")&d.subset.isin(["all_valid","stable_exact_08"])].copy()
        d=d.dropna(subset=["lo","hi"])
        if len(d):
            fig,ax=plt.subplots(figsize=(9,max(3,0.44*len(d))));y=np.arange(len(d))
            for i,r in enumerate(d.itertuples()):
                color=cmap(.75 if r.subset=="all_valid" else .25)
                ax.hlines(i,r.lo,r.hi,color=color,lw=2);ax.scatter(r.delta,i,color=color,s=45,zorder=3)
            ax.axvline(0,color="black",ls="--");ax.set_yticks(y,[f"{r.reference.replace('_',' ')} | {r.subset.replace('_',' ')}" for r in d.itertuples()])
            ax.invert_yaxis();ax.set_xlabel("AUROC difference: Fusion Cross − comparator (95% bootstrap CI)");save(fig,"V2_02_bootstrap")
    d=read("E16_ablation_macro.csv")
    if len(d):
        z=d[(d.subset=="all_valid")&d.method.str.startswith(("ablate","fusion_cross","calibrated"))].dropna(subset=["auroc"]).sort_values("auroc")
        if len(z):
            fig,ax=plt.subplots(figsize=(8,max(4,len(z)*.35)));y=np.arange(len(z))
            colors=[cmap(.8 if x=="fusion_cross" else .38) for x in z.method]
            ax.barh(y,z.auroc-.5,left=.5,color=colors,alpha=.85);ax.set_yticks(y,z.method.str.replace("_"," "))
            ax.set_xlabel("Macro AUROC");ax.set_xlim(min(.45,z.auroc.min()-.03),max(.55,z.auroc.max()+.06))
            for i,v in enumerate(z.auroc):ax.text(v+.006,i,f"{v:.3f}",va="center",bbox=dict(facecolor=cream,edgecolor="none",alpha=.9,pad=1))
            save(fig,"V2_03_ablation")
    d=read("E18_budget_macro.csv")
    if len(d):
        fig,ax=plt.subplots(figsize=(7.8,5));ms=list(d.method.unique())
        for i,m in enumerate(ms):
            z=d[d.method==m].sort_values("samples").dropna(subset=["mean_tokens","auroc"])
            if len(z):ax.plot(z.mean_tokens,z.auroc,"o-",color=cmap(i/max(1,len(ms)-1)),label=m.replace("_"," "))
        ax.set_xlabel("Mean LLM tokens / question (cost proxy)");ax.set_ylabel("Macro AUROC");ax.legend(frameon=False,fontsize=9);save(fig,"V2_04_cost")
    d=read("E17_transfer_macro.csv")
    if len(d):
        z=d[d.subset=="all_valid"].pivot(index="method",columns="protocol",values="auroc").dropna()
        if len(z):
            fig,ax=plt.subplots(figsize=(8,4.1));y=np.arange(len(z))
            for i,r in enumerate(z.itertuples()):
                ax.plot([r.in_dataset,r.leave_dataset_out],[i,i],color="#777",lw=2)
            ax.scatter(z.in_dataset,y,color=cmap(.8),s=65,label="In-dataset");ax.scatter(z.leave_dataset_out,y,color=cmap(.25),s=65,label="Leave dataset out")
            ax.set_yticks(y,z.index.str.replace("_"," "));ax.set_xlabel("Macro AUROC");ax.legend(frameon=False);save(fig,"V2_05_transfer")
    d=read("E22_evidence_paired.csv")
    if len(d):
        z=d[d.dataset!="ALL"];y=np.arange(len(z))
        fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
        for ax,pre,post,lab in [(axes[0],"closed_error","evidence_error","EM error rate"),(axes[1],"closed_sw","evidence_sw","Stable EM-error rate")]:
            for i,r in enumerate(z.itertuples()):
                x=getattr(r,pre);v=getattr(r,post);ax.annotate("",xy=(v,i),xytext=(x,i),arrowprops=dict(arrowstyle="->",color=cmap(.75 if v<x else .15),lw=2))
            ax.scatter(z[pre],y,color="#555",s=32,label="Closed");ax.scatter(z[post],y,color=cmap(.65),s=32,label="Evidence");ax.set_xlabel(lab);ax.set_xlim(0,1);ax.legend(frameon=False)
        axes[0].set_yticks(y,[f"{r.dataset} · {r.model}" for r in z.itertuples()]);save(fig,"V2_06_evidence")
    log(f"Figures saved in {figdir}")

def report(out,primary,total,mock):
    lines=["# StableWrong V2 — CPU analysis", "",f"- Input generations: {total:,}",f"- Primary scope: {primary}",f"- Mock: {mock}",
           "- Labels: exact-match errors unless explicitly identified as F1 proxies or adjudicated human labels.",
           "- Macro metrics use equal-weight dataset/model/condition cells; finite-cell counts are reported.",
           "- Bootstrap: paired, group-cluster resampling within datasets; no significance claim from missing/invalid replicates.",
           "- Human annotation is NOT complete until independent labels are supplied.",
           "- LLM token/call cost is a proxy, not equal-FLOP or wall-clock inference cost.",""]
    for file,title,query,cols in [
        ("E13_detection_macro.csv","Primary / stable-only detection",lambda x:x[(x.cohort=="common_core")&x.subset.isin(["all_valid","stable_exact_08"])].sort_values(["subset","auroc"],ascending=[True,False]),["subset","method","cells","n_total","auroc","ap","aurc"]),
        ("E14_bootstrap_macro.csv","Paired bootstrap vs strongest baseline",lambda x:x[(x.metric=="auroc")&x.reference.eq("cross_disagree")],["subset","reference","delta","lo","hi","bootstrap_n","cells"]),
        ("E17_transfer_macro.csv","Transfer",lambda x:x[x.subset=="all_valid"],["protocol","method","auroc","ap","aurc","n_total"]),
        ("E22_evidence_paired.csv","Evidence",lambda x:x,["dataset","model","n_pairs","closed_error","evidence_error","closed_sw","evidence_sw"])]:
        p=out/file
        if not p.exists() or p.stat().st_size<=1:continue
        z=query(pd.read_csv(p))
        lines+=["## "+title,"","| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |"]
        for _,r in z.iterrows():lines.append("| "+" | ".join(f"{r.get(k):.4f}" if isinstance(r.get(k),(float,np.floating)) else str(r.get(k)) for k in cols)+" |")
        lines+=[""]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    log(f"REPORT: {out/'REPORT.md'}")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="/home/tahiti/StableWrong")
    p.add_argument("--run",default="runs/full")
    p.add_argument("--out",default="STATS/V2")
    p.add_argument("--figdir",default="FIGURES/V2")
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--audit-per-stratum",type=int,default=8)
    p.add_argument("--audit-labels",type=Path)
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--only",nargs="+",choices=[f"E{i}" for i in range(13,23)],help="Run selected blocks; existing unrelated outputs preserved.")
    p.add_argument("--plots-only",action="store_true")
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--allow-mock",action="store_true")
    a=p.parse_args()
    require(a.bootstrap>=1 and a.workers>=1 and a.audit_per_stratum>=1,"Positive arguments required")
    root=Path(a.root).resolve()
    run=root/a.run;out=root/a.out;figdir=root/a.figdir
    require(out.resolve()!= (run/"report").resolve(),"Do not overwrite original report")
    out.mkdir(parents=True,exist_ok=True)
    if a.plots_only:plot(out,figdir);return
    df,pred,base,t,cfg,primary,total,mock=load(root,run,a.allow_mock)
    if a.audit_only:
        E15(root,run,t,out,a.audit_per_stratum,a.audit_labels)
        if (out/"manifest.json").exists() and (out/"E15_audit_weighted.csv").exists():
            mm=json.loads((out/"manifest.json").read_text());q=pd.read_csv(out/"E15_audit_weighted.csv")
            mm["human_audit_complete"]=bool(len(q[q.group=="all"]) and q[q.group=="all"].complete.all())
            (out/"manifest.json").write_text(json.dumps(mm,indent=2)+"\n")
        return
    selected=set(a.only or [f"E{i}" for i in range(13,23)])
    if "E13" in selected:E13(t,out)
    if "E14" in selected:E14(t,out,a.bootstrap,a.workers)
    if "E15" in selected:E15(root,run,t,out,a.audit_per_stratum,a.audit_labels)
    if "E16" in selected:E16(base,out)
    if "E17" in selected:E17(base,out)
    if "E18" in selected:E18(df,pred,primary,out);E18_policy(df,out)
    if "E19" in selected:E19(pred,primary,out)
    if "E20" in selected:E20(run,out)
    if "E21" in selected:E21(t,out)
    if "E22" in selected:E22(t,out,a.bootstrap)
    report(out,primary,total,mock)
    manifest={"input_run":str(run),"input_generations":total,"mock":mock,"primary":primary,"test_targets":len(t),
              "bootstrap_reps":a.bootstrap,"seed":SEED,"features":FULL,"human_audit_complete":False,
              "labels":"automatic EM proxies; human audit separate","status":"statistics_complete" if not a.only else "selected_blocks_complete","selected_blocks":sorted(selected)}
    if (out/"E15_audit_weighted.csv").exists():
        q=pd.read_csv(out/"E15_audit_weighted.csv")
        manifest["human_audit_complete"]=bool(len(q[q.group=="all"]) and q[q.group=="all"].complete.all())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    if not a.no_plots:
        try:plot(out,figdir)
        except ImportError as e:log(f"Optional plotting unavailable: {e}; run --plots-only in a plotting environment.")
    log("STABLEWRONG V2 COMPLETE")

if __name__=="__main__":main()
