"""Supplemental reconstruction of analysis; not the missing original analysis script.
Run locally: python analyze_results.py emails_clean.csv extracted_results_dir analysis_private
Uses private row-order manifests to align saved probabilities. No email text in output.
"""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from run_baselines import CLASSES, make_model, keyword_predict, pick_threshold, pred_with_threshold


def score(y, p):
    pr, re, f, n = precision_recall_fscore_support(y,p,labels=[0,1,2],zero_division=0)
    k=int(((y==0)&(p==0)).sum()); total=int((y==0).sum())
    if total:
        z=1.95996398454; ph=k/total; den=1+z*z/total
        mid=(ph+z*z/(2*total))/den; half=z*math.sqrt(ph*(1-ph)/total+z*z/(4*total**2))/den
        ci=[max(0,mid-half),min(1,mid+half)]
    else: ci=None
    return dict(n=len(y), accuracy=float(np.mean(y==p)), macro_f1=float(f.mean()),precision=pr.tolist(),recall=re.tolist(),f1=f.tolist(),support=n.tolist(),action_recall_wilson=ci)


def tune(kind,tr,va):
    grid=itertools.product([(1,1),(1,2)], [.03,.1,.3,1.] if kind=='nb' else [.1,1.,5.,20.])
    best=None
    for ng,v in grid:
        m=make_model(kind); m.set_params(f__t__ngram_range=ng, **({'c__alpha':v} if kind=='nb' else {'c__C':v}))
        m.fit(tr,tr.y); s=f1_score(va.y,m.predict(va),average='macro',labels=[0,1,2],zero_division=0)
        if best is None or s>best[0]: best=(s,m,ng,v)
    return best


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('data'); ap.add_argument('saved'); ap.add_argument('out'); ap.add_argument('--bootstrap',type=int,default=2000); a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.data); d['y']=d.label.map({v:i for i,v in enumerate(CLASSES)})
    assert d.id.is_unique and not d.y.isna().any(); assert d.groupby('conversation_id').split.nunique().max()==1
    tr,va,te=[d[d.split==s].reset_index(drop=True) for s in ['train','val','test']]; y=te.y.to_numpy(); pred={}; probs={}; valprobs={}; thresholds={}; selected={}
    pred['majority']=np.full(len(te),int(tr.y.mode().iloc[0])); pred['keyword']=keyword_predict(te.text)
    for kind in ['nb','lr_text','lr_sender']:
        s,m,ng,v=tune(kind,tr,va); selected[kind]={'validation_macro_f1':s,'ngram':ng,'parameter':v}
        pv=m.predict_proba(va); pt=m.predict_proba(te); oof=np.zeros((len(tr),3))
        for i,j in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=0).split(tr,tr.y,groups=tr.conversation_id):
            m.fit(tr.iloc[i],tr.y.iloc[i]); oof[j]=m.predict_proba(tr.iloc[j])
        t=pick_threshold(np.vstack([oof,pv]),np.r_[tr.y,va.y]); probs[kind]=pt; valprobs[kind]=pv; thresholds[kind]=t; pred[kind]=pt.argmax(1)
    for folder in sorted(Path(a.saved).glob('out_*')):
        manifest=folder/'row_order.json'
        if not manifest.exists(): continue
        order=json.loads(manifest.read_text()); test_index={str(x):i for i,x in enumerate(order['test'])}; val_index={str(x):i for i,x in enumerate(order['val'])}
        ti=[test_index[str(x)] for x in te.id]; vi=[val_index[str(x)] for x in va.id]
        ft=folder/'results_ft.json'; em=folder/'results_embed.json'
        if ft.exists():
            pt=np.mean([np.load(p,allow_pickle=False)[ti] for p in sorted(folder.glob('test_probs_seed*.npy'))],axis=0); pv=np.mean([np.load(p,allow_pickle=False)[vi] for p in sorted(folder.glob('val_probs_seed*.npy'))],axis=0); j=json.loads(ft.read_text())
        elif em.exists():
            pt=np.load(folder/'test_probs.npy',allow_pickle=False)[ti]; pv=np.load(folder/'val_probs.npy',allow_pickle=False)[vi]; j=json.loads(em.read_text())
        else: continue
        name=folder.name; probs[name]=pt; valprobs[name]=pv; thresholds[name]=j['threshold']; pred[name]=pt.argmax(1)
    summary={k:score(y,v) for k,v in pred.items()}; seen=te.sender_domain.isin(tr.sender_domain).to_numpy(); seen_hash=te.sender_hash.isin(tr.sender_hash).to_numpy()
    subgroups={}; sweeps={}
    for k,p in probs.items():
        tuned=pred_with_threshold(p,thresholds[k]); summary[k+'_saved_rule']=score(y,tuned)
        for name,mask in [('seen_domain',seen),('unseen_domain',~seen),('seen_hash',seen_hash),('unseen_hash',~seen_hash)]:
            if mask.any(): subgroups.setdefault(k,{})[name]={'default':score(y[mask],pred[k][mask]),'tuned':score(y[mask],tuned[mask])}
        pv=valprobs[k]; options=[]
        for t in np.unique(np.r_[0,pv[:,0],1]):
            s=score(va.y.to_numpy(),pred_with_threshold(pv,t)); options.append({'threshold':float(t),'macro_f1':s['macro_f1'],'action_recall':s['recall'][0]})
        eligible=[x for x in options if x['action_recall']>=.9]; best=max(eligible,key=lambda x:x['macro_f1']) if eligible else None
        sweeps[k]={'validation_curve':options,'selected':best,'test':score(y,pred_with_threshold(p,best['threshold'])) if best else None}
    # Paired cluster bootstrap; two-sided empirical sign-tail p-values, Holm adjustment.
    rng=np.random.default_rng(0); groups=[np.array(v) for v in te.groupby('conversation_id',dropna=False).indices.values()]; samples=[np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]) for _ in range(a.bootstrap)]
    boot={k:np.array([f1_score(y[i],v[i],average='macro',labels=[0,1,2],zero_division=0) for i in samples]) for k,v in pred.items()}
    tests=[]
    for k,l in itertools.combinations(pred,2):
        diff=boot[k]-boot[l]; p=min(1.,2*min((1+(diff<=0).sum())/(1+len(diff)),(1+(diff>=0).sum())/(1+len(diff))))
        tests.append({'a':k,'b':l,'difference':summary[k]['macro_f1']-summary[l]['macro_f1'],'ci':np.quantile(diff,[.025,.975]).tolist(),'p':p})
    running=0.
    for i,r in enumerate(sorted(tests,key=lambda x:x['p'])):
        running=max(running,min(1.,(len(tests)-i)*r['p'])); r['holm_p']=running
    curves=[]
    for fraction in [.25,.5,.75,1.]:
        subset=tr.groupby('y',group_keys=False).sample(frac=fraction,random_state=0)
        for kind in ['lr_text','lr_sender']:
            m=make_model(kind); m.set_params(f__t__ngram_range=selected[kind]['ngram'],c__C=selected[kind]['parameter']); m.fit(subset,subset.y)
            curves.append({'model':kind,'train_n':len(subset),'validation':score(va.y.to_numpy(),m.predict(va))})
    for name,obj in [('metrics',summary),('selected_hyperparameters',selected),('paired_bootstrap',tests),('sender_subgroups',subgroups),('threshold_sweeps',sweeps),('learning_curves',curves)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=2))
    print('Analysis written to',out)
if __name__=='__main__': main()
