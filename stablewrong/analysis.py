from __future__ import annotations
import itertools, math
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .core import *

def mean(a):
    a=[float(x) for x in a if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else np.nan
def key(r):
    return norm(r["answer"]) if r["status"]=="valid" else "\x00"+r["status"]
def riskcurve(y,s):
    # Expected risk at each rank with random ordering inside ties.
    y=np.asarray(y,dtype=float);s=np.asarray(s,dtype=float)
    order=np.argsort(s,kind="stable");y=y[order];s=s[order]
    expected=np.zeros(len(y));i=0
    while i<len(y):
        j=i+1
        while j<len(y) and s[j]==s[i]:j+=1
        expected[i:j]=y[i:j].mean();i=j
    risk=np.cumsum(expected)/np.arange(1,len(y)+1)
    return np.arange(1,len(y)+1)/len(y),risk
def metrics(y,s):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float)
    mask=np.isfinite(s);y=y[mask];s=s[mask]
    if not len(y):return dict(n=0)
    cov,risk=riskcurve(y,s)
    return dict(n=len(y),error_rate=float(y.mean()),auroc=float(roc_auc_score(y,s)) if len(set(y))==2 else np.nan,
      ap=float(average_precision_score(y,s)) if len(set(y))==2 else np.nan,aurc=float(np.mean(risk)),
      excess_aurc=float(np.mean(risk)-np.mean(riskcurve(y,y)[1])),
      risk_50=float(risk[max(0,math.ceil(.5*len(y))-1)]),risk_80=float(risk[max(0,math.ceil(.8*len(y))-1)]),
      risk_90=float(risk[max(0,math.ceil(.9*len(y))-1)]))
def get_rows(c,cfg):
    items=item_map(c);g=defaultdict(list);targets={}
    for r in c.execute("SELECT t.*,r.raw,r.answer,r.status,r.em,r.f1,r.nll,r.token_entropy,r.input_tokens,r.output_tokens,r.seconds FROM tasks t JOIN results r ON t.id=r.id"):
        row=dict(r);k=(r["item_id"],r["model"],r["condition"])
        if r["kind"]=="target":targets[k]=row
        else:g[k].append(row)
    sem=defaultdict(dict)
    for r in c.execute("SELECT * FROM semantic"):sem[(r["item_id"],r["method"])][(r["a"],r["b"])]=r["score"]
    verification={r["id"]:dict(r) for r in c.execute("SELECT * FROM verification")}
    rows=[]; primary=cfg["primary_temperature"]
    for k,target in sorted(targets.items()):
        iid,model,cond=k; it=items[iid]; samples=g[k]
        other=[targets[(iid,m,cond)] for m in cfg["models"] if m!=model and (iid,m,cond) in targets]
        v=verification.get(target["id"],{})
        allkeys=set(key(r) for r in samples+[target]+other);tk=key(target)
        maps={}
        for method,threshold in (("nli",cfg["nli_threshold"]),("embedding",cfg["embedding_threshold"])):
            data=sem[(iid,method)]
            realkeys=[x for x in allkeys if not x.startswith("\x00")]
            need=list(itertools.combinations(sorted(realkeys),2))
            if it.get("options"):maps[method]=(lambda a,b:a==b)
            elif meta(c,"semantic_model:"+method) is not None and all(pair in data for pair in need):
                def eq(a,b,data=data,threshold=threshold):return a==b or (not a.startswith("\x00") and not b.startswith("\x00") and data.get(tuple(sorted((a,b))),-1)>=threshold)
                maps[method]=eq
        scopes={}
        for p in cfg["prompts"]:
            for temp in cfg["temperatures"]:
                group=[r for r in samples if r["variant"]==p and r["temp"]==temp]
                scopes[f"{p}@{temp:g}"]=(group,cfg["samples"])
        scopes["prompts_primary"]=([r for r in samples if r["temp"]==primary],len(cfg["prompts"])*cfg["samples"])
        scopes["all"]=(samples,len(cfg["prompts"])*len(cfg["temperatures"])*cfg["samples"])
        for n in range(2,cfg["samples"]+1):
            scopes[f"budget_{n}"]=([r for r in samples if r["variant"]=="direct" and r["temp"]==primary and r["sample"]<n],n)
        for scope,(ss,expected) in scopes.items():
            if len(ss)!=expected or any(r["status"]=="too_long" for r in ss):continue
            if target["status"]=="too_long":continue
            ks=[key(r) for r in ss]; valid=[r for r in ss if r["status"]=="valid"]
            support=mean([x==tk for x in ks])
            pair=list(itertools.combinations(ks,2))
            vals=[jaccard(a,b) if not a.startswith("\x00") and not b.startswith("\x00") else float(a==b) for a,b in pair]
            row=dict(item_id=iid,group_id=it["group_id"],dataset=it["dataset"],fold=it["fold"],model=model,condition=cond,scope=scope,
              target_id=target["id"],target_status=target["status"],target_answer=target["answer"],
              correct=target["em"],f1=target["f1"],wrong=1-target["em"],n_samples=len(ss),sample_accuracy=mean([r["em"] for r in ss]),
              invalid_rate=1-len(valid)/len(ss),exact_agreement=support,exact_disagree=1-support,
              modal_share=max(Counter(ks).values())/len(ks),discrete_entropy=entropy(ks)/math.log(len(ks)),
              lexical_disagree=1-mean(vals),target_nll=target["nll"],target_token_entropy=target["token_entropy"],
              sample_nll=mean([r["nll"] for r in ss]),sample_token_entropy=mean([r["token_entropy"] for r in ss]),
              cross_disagree=1-mean([key(o)==tk for o in other]) if len(other)==len(cfg["models"])-1 and all(o["status"]!="too_long" for o in other) else np.nan,
              verification_risk={"SUPPORTED":0.0,"UNKNOWN":0.5,"CONTRADICTED":1.0}.get(v.get("verdict"),np.nan),
              verification_verdict=v.get("verdict","NOT_RUN"),greedy_tokens=target["input_tokens"]+target["output_tokens"],
              sample_tokens=sum(r["input_tokens"]+r["output_tokens"] for r in ss),
              cross_tokens=sum(o["input_tokens"]+o["output_tokens"] for o in other),verification_tokens=v.get("input_tokens",0)+v.get("output_tokens",0))
            for method,eq in maps.items():
                mapping=cluster_complete(ks,eq)
                labels=[mapping[x] for x in ks]
                row[method+"_entropy"]=entropy(labels)/math.log(len(labels))
                row[method+"_disagree"]=1-mean([eq(x,tk) for x in ks])
                if len(other)==len(cfg["models"])-1 and all(o["status"]!="too_long" for o in other):
                    row["cross_"+method+"_disagree"]=1-mean([eq(key(o),tk) for o in other])
            rows.append(row)
    return pd.DataFrame(rows),targets

FEATURES=["exact_disagree","discrete_entropy","lexical_disagree","target_nll","target_token_entropy","sample_nll","sample_token_entropy","invalid_rate","nli_entropy","nli_disagree","embedding_entropy","embedding_disagree","cross_disagree","cross_nli_disagree","cross_embedding_disagree","verification_risk"]
def ece(y,p,bins=10):
    y=np.asarray(y);p=np.asarray(p);k=np.minimum((p*bins).astype(int),bins-1)
    return sum(np.mean(k==i)*abs(y[k==i].mean()-p[k==i].mean()) for i in range(bins) if np.any(k==i))
def fit_prob(cal,tst,cols):
    a=cal[cols].astype(float);b=tst[cols].astype(float)
    ok=a.notna().all(axis=1);testok=b.notna().all(axis=1)
    out=pd.Series(np.nan,index=tst.index)
    if ok.sum()<15 or cal.loc[ok,"wrong"].nunique()<2 or not testok.any():return out
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=42))
    lr.fit(a[ok],cal.loc[ok,"wrong"]);out.loc[testok]=lr.predict_proba(b[testok])[:,1]
    return out

def bootstrap_diff(df,a,b,reps,seed):
    df=df.dropna(subset=[a,b]); groups=list(df.groupby("group_id").indices.values())
    if len(groups)<5 or df["wrong"].nunique()<2:return []
    y=df.wrong.to_numpy();aa=df[a].to_numpy();bb=df[b].to_numpy()
    rng=np.random.default_rng(seed);values=defaultdict(list)
    for _ in range(reps):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if len(set(y[ix]))<2:continue
        ma=metrics(y[ix],aa[ix]);mb=metrics(y[ix],bb[ix])
        for m in ("auroc","ap","aurc"):values[m].append(ma[m]-mb[m])
    m1=metrics(y,aa);m2=metrics(y,bb)
    return [dict(method=a,reference=b,metric=m,n=len(df),bootstrap_n=len(v),delta=m1[m]-m2[m],lo=np.quantile(v,.025),hi=np.quantile(v,.975)) for m,v in values.items() if v]

def analyze(c,cfg,out,allow_partial=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    total=c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0];done=c.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    if not allow_partial and total!=done:raise RuntimeError(f"Only {done}/{total} generations; use --allow-partial for exploratory diagnostics.")
    df,targets=get_rows(c,cfg)
    if df.empty:raise RuntimeError("No complete groups yet.")
    primary=f"direct@{cfg['primary_temperature']:g}"
    # All target outcomes, including refusals/parse failures/context overflow.
    tg=pd.DataFrame([dict(item_id=k[0],model=k[1],condition=k[2],dataset=k[0].split(":")[0],status=v["status"],em=v["em"],f1=v["f1"]) for k,v in targets.items()])
    tg.groupby(["dataset","model","condition","status"]).size().rename("n").reset_index().to_csv(out/"target_status.csv",index=False)
    tg.groupby(["dataset","model","condition"]).agg(n=("em","size"),em=("em","mean"),f1=("f1","mean")).reset_index().to_csv(out/"target_accuracy_all.csv",index=False)
    df.to_csv(out/"question_scores_all.csv",index=False)
    val=df[df.target_status=="valid"].copy()
    val["stable_exact"]=val.exact_agreement>=cfg["stable_threshold"]-1e-10
    if "nli_disagree" in val:val["stable_nli"]=np.where(val.nli_disagree.notna(),val.nli_disagree<=1-cfg["stable_threshold"]+1e-10,np.nan)
    results=[];stable=[];calibration=[];boots=[];preds=[]
    features=[x for x in FEATURES if x in val]
    groupcols=["dataset","model","condition","scope"]
    for g,d in val.groupby(groupcols):
        labels=dict(zip(groupcols,g));cal=d[d.fold=="cal"];test=d[d.fold=="test"].copy()
        if test.empty:continue
        for stability in ["stable_exact"]+(["stable_nli"] if "stable_nli" in test else []):
            z=test[test[stability].notna()];s=z[stability].astype(bool);w=z.wrong.astype(bool)
            stable.append({**labels,"stability":stability,"n":len(z),"stable_n":int(s.sum()),"wrong_n":int(w.sum()),"stable_wrong_n":int((s&w).sum()),
              "stable_correct_n":int((s&~w).sum()),"unstable_wrong_n":int((~s&w).sum()),"unstable_correct_n":int((~s&~w).sum()),
              "stable_wrong_rate":mean(s&w),"wrong_given_stable":mean(w[s]),"stable_given_wrong":mean(s[w]),"correct_rate":mean(~w),
              "stable_wrong_f1_lt_08":mean(s&(z.f1<.8))})
        for f in features:
            results.append({**labels,"method":f,**metrics(test.wrong,test[f])})
        # Distinguish single-model feature set from more costly cross-model and evidence verification.
        sets={"fusion_local":["exact_disagree","discrete_entropy","lexical_disagree","target_nll","target_token_entropy","invalid_rate"],
              "fusion_semantic":["exact_disagree","nli_disagree","nli_entropy","target_nll","target_token_entropy","invalid_rate"],
              "fusion_cross":["exact_disagree","discrete_entropy","target_nll","target_token_entropy","cross_disagree"],
              "fusion_evidence":["exact_disagree","discrete_entropy","target_nll","target_token_entropy","verification_risk"]}
        for f in features:
            p=fit_prob(cal,test,[f]);valid=p.notna()
            if valid.any():calibration.append({**labels,"method":f,"n":int(valid.sum()),"brier":brier_score_loss(test.loc[valid,"wrong"],p[valid]),"ece":ece(test.loc[valid,"wrong"],p[valid])})
        for f,cols in sets.items():
            if not all(x in test for x in cols):continue
            test[f]=fit_prob(cal,test,cols);valid=test[f].notna()
            if valid.any():
                results.append({**labels,"method":f,**metrics(test.wrong,test[f])})
                calibration.append({**labels,"method":f,"n":int(valid.sum()),"brier":brier_score_loss(test.loc[valid,"wrong"],test.loc[valid,f]),"ece":ece(test.loc[valid,"wrong"],test.loc[valid,f])})
        if g[-1]==primary:
            for f in ["nli_entropy","nli_disagree","cross_disagree","verification_risk","fusion_local","fusion_cross","fusion_evidence"]:
                if f in test:
                    for b in bootstrap_diff(test,f,"exact_disagree",cfg["bootstrap_reps"],seed_of(cfg["seed"],g,f)):
                        boots.append({**labels,**b})
        preds.append(test)
    pd.DataFrame(results).to_csv(out/"detection_metrics.csv",index=False)
    pd.DataFrame(stable).to_csv(out/"stability_quadrants.csv",index=False)
    pd.DataFrame(calibration).to_csv(out/"calibration_metrics.csv",index=False)
    pd.DataFrame(boots).to_csv(out/"paired_bootstrap.csv",index=False)
    if not preds:raise RuntimeError("No valid test targets.")
    pred=pd.concat(preds,ignore_index=True);pred.to_csv(out/"test_predictions.csv",index=False)
    # Matched method comparisons and accounting for additional inference cost.
    matched=[];cost=[];thresholds=[]
    for g,d in pred.groupby(groupcols):
        labels=dict(zip(groupcols,g))
        for threshold in (.6,.8,1.0):
            for f in ("exact_disagree","nli_disagree"):
                if f not in d:continue
                z=d.dropna(subset=[f]);s=(1-z[f])>=threshold-1e-10
                thresholds.append({**labels,"method":f,"threshold":threshold,"n":len(z),"stable_rate":mean(s),"stable_wrong_rate":mean(s*z.wrong),"wrong_given_stable":mean(z.wrong[s])})
        for f in features+["fusion_local","fusion_semantic","fusion_cross","fusion_evidence"]:
            if f not in d:continue
            z=d.dropna(subset=["exact_disagree",f])
            if not len(z):continue
            a=metrics(z.wrong,z[f]);b=metrics(z.wrong,z.exact_disagree)
            matched.append({**labels,"method":f,"n":len(z),"auroc":a.get("auroc"),"baseline_auroc":b.get("auroc"),"ap":a.get("ap"),"baseline_ap":b.get("ap"),"aurc":a.get("aurc"),"baseline_aurc":b.get("aurc"),"risk_80":a.get("risk_80"),"baseline_risk_80":b.get("risk_80")})
            only_greedy=f in ("target_nll","target_token_entropy")
            only_cross=f in ("cross_disagree","cross_nli_disagree","cross_embedding_disagree")
            only_verify=f=="verification_risk"
            samp=not (only_greedy or only_cross or only_verify)
            cross=only_cross or f=="fusion_cross";ver=only_verify or f=="fusion_evidence"
            tokens=z.greedy_tokens+samp*z.sample_tokens+cross*z.cross_tokens+ver*z.verification_tokens
            cost.append({**labels,"method":f,"n":len(z),"mean_llm_tokens":mean(tokens),"sample_calls":int(z.n_samples.iloc[0]) if samp else 0,"cross_calls":len(cfg["models"])-1 if cross else 0,"verify_calls":int(ver),"auxiliary_encoder_cost_not_in_llm_tokens":f.startswith(("nli","embedding","cross_nli","cross_embedding")) or f=="fusion_semantic"})
    pd.DataFrame(matched).to_csv(out/"matched_detection_metrics.csv",index=False)
    pd.DataFrame(cost).to_csv(out/"inference_cost.csv",index=False)
    pd.DataFrame(thresholds).to_csv(out/"threshold_sensitivity.csv",index=False)
    # Leave-one-dataset-out: calibrate on calibration rows from other datasets only.
    transfer=[]
    base=val[val.scope==primary]
    for (dataset,model,condition),d in base[base.fold=="test"].groupby(["dataset","model","condition"]):
        train=base[(base.fold=="cal")&(base.dataset!=dataset)&(base.model==model)&(base.condition==condition)]
        for f,cols in {"exact_disagree":["exact_disagree"],"target_nll":["target_nll"],"fusion_local":["exact_disagree","discrete_entropy","lexical_disagree","target_nll","target_token_entropy","invalid_rate"]}.items():
            q=fit_prob(train,d,cols);ok=q.notna()
            if ok.any():transfer.append(dict(dataset=dataset,model=model,condition=condition,method=f,n_cal=len(train),**metrics(d.loc[ok,"wrong"],q[ok]),brier=brier_score_loss(d.loc[ok,"wrong"],q[ok]),ece=ece(d.loc[ok,"wrong"],q[ok])))
    pd.DataFrame(transfer).to_csv(out/"leave_dataset_out.csv",index=False)
    # Matched closed/evidence comparison: same question and model, common valid target subset.
    t=pred[pred.scope==primary]
    paired=t[t.condition=="closed"].merge(t[t.condition=="evidence"],on=["item_id","model","dataset"],suffixes=("_closed","_evidence"))
    if not paired.empty:
        paired["fixed_by_evidence"]=(paired.wrong_closed==1)&(paired.wrong_evidence==0)
        paired["broken_by_evidence"]=(paired.wrong_closed==0)&(paired.wrong_evidence==1)
        paired["stable_wrong_closed"]=(paired.wrong_closed==1)&(paired.stable_exact_closed)
        paired["stable_wrong_evidence"]=(paired.wrong_evidence==1)&(paired.stable_exact_evidence)
        paired.to_csv(out/"paired_evidence_questions.csv",index=False)
        paired.groupby(["dataset","model"]).agg(n=("item_id","size"),closed_error=("wrong_closed","mean"),evidence_error=("wrong_evidence","mean"),fixed=("fixed_by_evidence","mean"),broken=("broken_by_evidence","mean"),closed_stable_wrong=("stable_wrong_closed","mean"),evidence_stable_wrong=("stable_wrong_evidence","mean")).reset_index().to_csv(out/"paired_evidence_summary.csv",index=False)
    # Manual audit examples, stratified by quadrant; labels here are automatic and must be checked.
    items=item_map(c);audit=[]
    for _,g in t.groupby(["dataset","model","condition","stable_exact","wrong"]):
        for _,r in g.sample(min(8,len(g)),random_state=cfg["seed"]).iterrows():
            it=items[r.item_id]
            audit.append(dict(item_id=r.item_id,model=r.model,condition=r.condition,question=it["question"],gold=" | ".join(it["gold"]),options=jd(it.get("options",[])),answer=r.target_answer,automatic_em=r.correct,agreement=r.exact_agreement,context=it["context"],human_correct="",human_notes=""))
    pd.DataFrame(audit).to_csv(out/"manual_audit.csv",index=False)
    from .plots import make_plots
    make_plots(pred,pd.DataFrame(results),pd.DataFrame(stable),out,primary,meta(c,"mock"))
    write_json(out/"analysis_manifest.json",dict(version=VERSION,mock=meta(c,"mock"),total=total,done=done,valid_test_rows=len(pred),primary=primary,config_hash=digest(cfg)))
    print(f"Report: {out} | {done}/{total} generations | {len(t)} primary valid test targets")
