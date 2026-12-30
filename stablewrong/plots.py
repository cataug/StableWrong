from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .analysis import riskcurve

COLORS={"qwen3_8b":"#386CB0","gemma3_12b":"#E08214","mistral_7b":"#1B9E77"}
METHOD_NAMES={"exact_disagree":"Exact disagreement","discrete_entropy":"Discrete entropy","lexical_disagree":"Lexical disagreement","nli_entropy":"NLI cluster entropy","nli_disagree":"NLI disagreement","target_nll":"Target NLL","target_token_entropy":"Token entropy","cross_disagree":"Cross-model disagreement","verification_risk":"Evidence verification","fusion_local":"Calibrated local fusion","fusion_cross":"Calibrated cross-model fusion","fusion_evidence":"Calibrated evidence fusion"}
def make_plots(pred,metrics,stable,out,primary,mock):
    out=Path(out)/"figures";out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42,"figure.dpi":125})
    def save(fig,name):
        if mock:fig.suptitle("SYNTHETIC PIPELINE TEST — NOT EXPERIMENTAL RESULTS",fontsize=9,color="#A62722")
        fig.tight_layout();fig.savefig(out/(name+".pdf"),bbox_inches="tight");fig.savefig(out/(name+".png"),dpi=220,bbox_inches="tight");plt.close(fig)
    df=pred[pred.scope==primary]
    if df.empty:return
    datasets=sorted(df.dataset.unique())
    fig,axes=plt.subplots(len(datasets),1,figsize=(10,2.4*len(datasets)),squeeze=False)
    for ds,ax in zip(datasets,axes[:,0]):
        g=stable[(stable.dataset==ds)&(stable.scope==primary)&(stable.stability=="stable_exact")].sort_values(["condition","model"])
        bottom=np.zeros(len(g));x=np.arange(len(g))
        for k,label,col in [("stable_correct_n","Stable correct","#428F79"),("unstable_correct_n","Unstable correct","#B9D8CB"),("stable_wrong_n","Stable wrong","#BB4A4A"),("unstable_wrong_n","Unstable wrong","#EAC4C4")]:
            vals=g[k].to_numpy()/g.n.clip(lower=1).to_numpy()
            ax.bar(x,vals,bottom=bottom,color=col,label=label);bottom+=vals
        ax.set_title(ds,loc="left");ax.set_xticks(x,[f"{m}\n{c}" for m,c in zip(g.model,g.condition)],fontsize=8);ax.set_ylim(0,1);ax.set_ylabel("Fraction")
    axes[0,0].legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.34),frameon=False,fontsize=8)
    save(fig,"01_quadrants")
    fig,axes=plt.subplots(2,(len(datasets)+1)//2,figsize=(10,7),squeeze=False)
    for ds,ax in zip(datasets,axes.flat):
        g=df[(df.dataset==ds)&(df.condition=="closed")]
        for m in g.model.unique():
            z=g[g.model==m];agg=z.groupby("exact_agreement").wrong.agg(["mean","size"]).reset_index()
            ax.plot(agg.exact_agreement,agg["mean"],"o-",label=m,color=COLORS.get(m),lw=1.5)
            for _,r in agg.iterrows():ax.annotate(str(int(r["size"])),(r.exact_agreement,r["mean"]),xytext=(0,5),textcoords="offset points",ha="center",fontsize=7)
        ax.set(xlabel="Agreement with target answer",ylabel="Observed error rate",title=ds,xlim=(-.05,1.05),ylim=(-.05,1.12));ax.legend(fontsize=7,frameon=False)
    for ax in list(axes.flat)[len(datasets):]:ax.axis("off")
    save(fig,"02_false_certainty")
    methods=["exact_disagree","nli_entropy","target_nll","cross_disagree","verification_risk","fusion_local","fusion_cross"]
    fig,axes=plt.subplots(2,(len(datasets)+1)//2,figsize=(11,7),squeeze=False)
    for ds,ax in zip(datasets,axes.flat):
        z=df[(df.dataset==ds)&(df.condition=="closed")]
        mf=[f for f in methods if f in z and z[f].notna().any()]
        # Only plot methods on a common eligible subset.
        common=z.dropna(subset=mf)
        for f in mf:
            if len(common):
                x,y=riskcurve(common.wrong,common[f]);ax.plot(x,y,label=METHOD_NAMES.get(f,f),lw=1.6)
        ax.set(xlabel="Coverage",ylabel="Risk (error rate)",title=f"{ds} (matched n={len(common)})",xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7,frameon=False)
    for ax in list(axes.flat)[len(datasets):]:ax.axis("off")
    save(fig,"03_risk_coverage")
    z=metrics[(metrics.scope==primary)&(metrics.method.isin(methods))].copy()
    if not z.empty:
        fig,ax=plt.subplots(figsize=(10,5))
        v=z.groupby("method").auroc.mean().sort_values()
        ax.barh([METHOD_NAMES.get(i,i) for i in v.index],v.values,color="#4477AA");ax.axvline(.5,ls="--",color="#888");ax.set_xlim(0,1);ax.set_xlabel("Mean AUROC across available strata (not matched)")
        save(fig,"04_detection_macro_auroc")
    budget=pred[pred.scope.str.startswith("budget_")].copy()
    if not budget.empty:
        budget["k"]=budget.scope.str.split("_").str[1].astype(int)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for model,g in budget.groupby("model"):
            v=g.groupby("k").agg(stable_wrong=("wrong",lambda x:0),agreement=("exact_agreement","mean"),tokens=("sample_tokens","mean"))
            r=g.assign(sw=g.wrong*g.stable_exact).groupby("k").sw.mean()
            axes[0].plot(r.index,r.values,"o-",label=model,color=COLORS.get(model));axes[1].plot(v.index,v.tokens,"o-",label=model,color=COLORS.get(model))
        axes[0].set(xlabel="Samples per question",ylabel="Stable-wrong fraction");axes[1].set(xlabel="Samples per question",ylabel="Input + generated tokens");axes[0].legend(frameon=False,fontsize=8)
        save(fig,"05_sampling_budget")
