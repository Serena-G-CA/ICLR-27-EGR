from pathlib import Path
import json, math, hashlib, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from sklearn.linear_model import Ridge, LinearRegression, HuberRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
import statsmodels.api as sm

BASE=20261006
LAM=np.array([0.03,0.06,0.10,0.18,0.30,0.45,0.65,0.82])
OUT=Path(__file__).resolve().parent / 'reproduced'

def seed(*x): return int(hashlib.sha256('|'.join(map(str,x)).encode()).hexdigest()[:8],16)
def gamma_log(T):
    t=np.arange(1,T+1,dtype=float); g=1/(t*np.log(t+1.)**2); return g/g.sum()

def make_supervised():
    d=sm.datasets.macrodata.load_pandas().data.copy()
    d['date']=d['year']+(d['quarter']-1)/4
    # lagged/derived macro predictors, all based on information available at t-1
    for c in ['infl','unemp','tbilrate','realint','realgdp','realcons','realinv','m1','cpi']:
        d[c+'_l1']=d[c].shift(1)
    for c in ['realgdp','realcons','realinv','m1','cpi']:
        d[c+'_g_l1']=100*np.log(d[c].shift(1)/d[c].shift(2))
    d['infl_l2']=d['infl'].shift(2); d['infl_l4']=d['infl'].shift(4)
    d=d.dropna().reset_index(drop=True)
    y=d['infl'].to_numpy(float)
    # model families / feature sets
    fs={
      'AR': ['infl_l1','infl_l2','infl_l4'],
      'rates': ['infl_l1','infl_l2','infl_l4','unemp_l1','tbilrate_l1','realint_l1'],
      'macro': ['infl_l1','infl_l2','infl_l4','unemp_l1','tbilrate_l1','realint_l1','realgdp_g_l1','realcons_g_l1','realinv_g_l1','m1_g_l1','cpi_g_l1'],
      'compact': ['infl_l1','unemp_l1','tbilrate_l1','realgdp_g_l1','m1_g_l1']
    }
    splits={
      'train': (d.date<1975),
      'search': ((d.date>=1975)&(d.date<1980)),
      'dev': ((d.date>=1980)&(d.date<1990)),
      'audit_90s': ((d.date>=1990)&(d.date<2000)),
      'audit_00s': ((d.date>=2000)&(d.date<2005)),
      'hidden': (d.date>=2005)
    }
    return d,y,fs,splits

def fit_bank():
    d,y,fs,splits=make_supervised(); models=[]; preds=[]; rows=[]
    # 4 feature sets x 5 ridge strengths = local-searchable 4x5 grid
    alphas=[0.0,0.1,1.0,10.0,100.0]
    tr=np.where(splits['train'])[0]
    for i,(fname,cols) in enumerate(fs.items()):
        X=d[cols].to_numpy(float)
        for j,a in enumerate(alphas):
            if a==0: est=make_pipeline(StandardScaler(),LinearRegression())
            else: est=make_pipeline(StandardScaler(),Ridge(alpha=a))
            est.fit(X[tr],y[tr]); p=est.predict(X)
            mid=i*len(alphas)+j; models.append((fname,a,cols)); preds.append(p)
            rows.append({'model_id':mid,'feature_set':fname,'alpha':a})
    preds=np.stack(preds)
    # bounded utility: 1 - clipped absolute error / 10 percentage points
    util=1-np.minimum(np.abs(preds-y[None,:]),2.0)/2.0
    correct={k:util[:,np.where(mask)[0]] for k,mask in splits.items() if k!='train'}
    grid=pd.DataFrame(rows)
    for k,a in correct.items(): grid[k+'_utility']=a.mean(1)
    coords=np.array([(i,j) for i in range(len(fs)) for j in range(len(alphas))],int)
    idmap=np.arange(len(models)).reshape(len(fs),len(alphas))
    return d,preds,correct,coords,idmap,grid

def propose(rng,inc,search_u,coords,idmap,M=8,scout_n=12):
    N=len(inc); ij=coords[inc]; off=rng.integers(-1,2,size=(N,M,2));
    cij=np.clip(ij[:,None,:]+off,[0,0],[idmap.shape[0]-1,idmap.shape[1]-1]); cids=idmap[cij[:,:,0],cij[:,:,1]]
    sid=rng.integers(0,search_u.shape[1],size=(N,M,scout_n)); sc=np.empty((N,M))
    for m in range(M): sc[:,m]=search_u[cids[:,m,None],sid[:,m,:]].mean(1)
    sc+=rng.random(sc.shape)*1e-12
    return cids[np.arange(N),np.argmax(sc,1)]

def sample_gain_matrix(rng,u,cand,inc,n):
    N=len(cand); idx=rng.integers(0,u.shape[1],size=(N,n))
    return u[cand[:,None],idx]-u[inc[:,None],idx]

def crossing(rng,u,cand,inc,B,delta,q):
    x=sample_gain_matrix(rng,u,cand,inc,B); y=(x-delta)/(1+delta)
    lw=np.cumsum(np.log1p(y[:,:,None]*LAM[None,None,:]),axis=1)
    le=logsumexp(lw,axis=2)-np.log(len(LAM)); hit=le>=np.log(q)[:,None]
    anyh=hit.any(1); first=np.zeros(len(cand),int); first[anyh]=np.argmax(hit[anyh],axis=1)+1
    return first

def final_loge(rng,u,cand,inc,B,delta):
    x=sample_gain_matrix(rng,u,cand,inc,B); y=(x-delta)/(1+delta)
    lw=np.log1p(y[:,:,None]*LAM[None,None,:]).sum(1)
    return logsumexp(lw,axis=1)-np.log(len(LAM))

def mean_gate(rng,u,cand,inc,B,delta): return sample_gain_matrix(rng,u,cand,inc,B).mean(1)>delta

def stagewise(rng,correct,envs,cand,inc,B,delta,q,alloc=False):
    N=len(cand); alive=np.ones(N,bool); used=np.zeros(N,float)
    for j,e in enumerate(envs):
        cap=((j+1)*B-used).astype(int) if alloc else np.full(N,B,int)
        idx=np.where(alive)[0]
        if not len(idx): break
        maxcap=int(cap[idx].max()); f=crossing(rng,correct[e],cand[idx],inc[idx],maxcap,delta,q[idx])
        h=(f>0)&(f<=cap[idx]); used[idx]+=np.where(h,f,cap[idx]); alive[idx]&=h
    return alive,used

def balance(rng,correct,envs,cand,inc,B,delta,q):
    N=len(cand); K=len(envs); wealth=np.ones((K,N,len(LAM))); loge=np.zeros((K,N)); crossed=np.zeros((K,N),bool); used=np.zeros(N,float)
    for _ in range(K*B):
        active=~crossed.all(0)
        if not active.any(): break
        scores=np.where(crossed,np.inf,loge); choice=np.argmin(scores,0); idx=np.where(active)[0]
        for ei,e in enumerate(envs):
            ii=idx[choice[idx]==ei]
            if not len(ii): continue
            jj=rng.integers(0,correct[e].shape[1],size=len(ii)); x=correct[e][cand[ii],jj]-correct[e][inc[ii],jj]
            y=(x-delta)/(1+delta); wealth[ei,ii]*=(1+y[:,None]*LAM[None,:]); ev=wealth[ei,ii].mean(1); loge[ei,ii]=np.log(ev); crossed[ei,ii]=ev>=q[ii]
        used[idx]+=1
    return crossed.all(0),used

def futility_stage(rng,u,cand,inc,B,delta,q):
    N=len(cand); wealth=np.ones((N,len(LAM))); active=np.ones(N,bool); crossed=np.zeros(N,bool); spent=np.zeros(N,float)
    ymax=(1-delta)/(1+delta); mx=np.log1p(LAM*ymax)
    for n in range(B):
        ii=np.where(active)[0]
        if not len(ii): break
        jj=rng.integers(0,u.shape[1],size=len(ii)); x=u[cand[ii],jj]-u[inc[ii],jj]; y=(x-delta)/(1+delta)
        wealth[ii]*=(1+y[:,None]*LAM[None,:]); spent[ii]+=1; ev=wealth[ii].mean(1); h=ev>=q[ii]
        crossed[ii[h]]=True; active[ii[h]]=False
        ii2=np.where(active)[0]
        if len(ii2):
            ub=(wealth[ii2]*np.exp((B-n-1)*mx)[None,:]).mean(1); active[ii2[ub<q[ii2]]]=False
    return crossed,spent

def run(method,correct,coords,idmap,N=800,T=12,M=8,B=160,delta=.005,alpha=.10):
    envs=['dev','audit_90s','audit_00s']; rng=np.random.default_rng(seed('E36',method,N,T,B,delta,alpha)); gam=gamma_log(T)
    # start from a deliberately weak incumbent (compact, alpha=0; id=15) so the closed loop contains both persistent alternatives and target-mismatch proposals
    inc=np.full(N,15,int); R=np.zeros(N,int); V=np.zeros(N,int); TA=np.zeros(N,int); S=np.zeros(N,int); cost=np.zeros(N,float); unsup=np.zeros(N,int)
    hidden0=correct['hidden'][inc].mean(1)
    for t in range(T):
        cand=propose(rng,inc,correct['search'],coords,idmap,M=M,scout_n=min(12,correct['search'].shape[1]))
        gains={e:correct[e][cand].mean(1)-correct[e][inc].mean(1) for e in envs}; stable=np.logical_and.reduce([gains[e]>delta for e in envs]); S+=stable
        hg=correct['hidden'][cand].mean(1)-correct['hidden'][inc].mean(1); q=1/(alpha*gam[t]*(R+1)); used=np.zeros(N)
        if method=='dev_mean': adopt=mean_gate(rng,correct['dev'],cand,inc,3*B,delta); used[:]=3*B
        elif method=='multi_env_mean':
            adopt=np.ones(N,bool)
            for e in envs: adopt &= mean_gate(rng,correct[e],cand,inc,B,delta)
            used[:]=3*B
        elif method=='fixed_anytime_iut':
            adopt=np.ones(N,bool)
            for e in envs: adopt &= crossing(rng,correct[e],cand,inc,B,delta,q)>0
            used[:]=3*B
        elif method=='fixed_endpoint_iut':
            adopt=np.ones(N,bool)
            for e in envs: adopt &= final_loge(rng,correct[e],cand,inc,B,delta)>=np.log(q)
            used[:]=3*B
        elif method=='stagewise_egr': adopt,used=stagewise(rng,correct,envs,cand,inc,B,delta,q,False)
        elif method=='egr_alloc': adopt,used=stagewise(rng,correct,envs,cand,inc,B,delta,q,True)
        elif method=='egr_balance': adopt,used=balance(rng,correct,envs,cand,inc,B,delta,q)
        elif method=='futility_iut':
            alive=np.ones(N,bool)
            for e in envs:
                ii=np.where(alive)[0]
                if not len(ii): break
                h,sp=futility_stage(rng,correct[e],cand[ii],inc[ii],B,delta,q[ii]); used[ii]+=sp; alive[ii]&=h
            adopt=alive
        else: raise ValueError(method)
        false=adopt&(~stable); unsup += adopt&(hg<=0); R+=adopt; V+=false; TA+=adopt&stable; cost+=used; inc=np.where(adopt,cand,inc)
    fdp=V/np.maximum(R,1); power=TA/np.maximum(S,1); ur=unsup/np.maximum(R,1)
    return {'method':method,'N':N,'T':T,'B':B,'delta':delta,'alpha':alpha,'fdr':fdp.mean(),'power':power.mean(),'evidence_per_candidate':(cost/T).mean(),'prob_any_false':(V>0).mean(),'unsupported_hidden_adoption_rate':ur.mean(),'final_hidden_utility':correct['hidden'][inc].mean(1).mean(),'hidden_utility_gain_from_start':correct['hidden'][inc].mean(1).mean()-hidden0.mean(),'mean_adoptions':R.mean(),'mean_false_adoptions':V.mean(),'mean_stable_proposals':S.mean(),'final_worst_declared_utility':np.min(np.stack([correct[e][inc].mean(1) for e in envs]),0).mean()}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t=time.time(); d,preds,correct,coords,idmap,grid=fit_bank();
    grid.to_csv(OUT/'E36_model_bank_metrics.csv',index=False)
    pd.DataFrame({'date':d['date'],'infl':d['infl']}).to_csv(OUT/'E36_macrodata_targets.csv',index=False)
    methods=['dev_mean','multi_env_mean','fixed_endpoint_iut','fixed_anytime_iut','futility_iut','stagewise_egr','egr_alloc','egr_balance']
    rows=[]
    for B in [100,200,400]:
        for m in methods:
            r=run(m,correct,coords,idmap,N=400,T=12,M=8,B=B,delta=.01,alpha=.10); rows.append(r); print(B,m,r)
    df=pd.DataFrame(rows); df.to_csv(OUT/'E36_summary.csv',index=False)
    df[df.B==200].to_csv(OUT/'table_E36_B200_paper_facing.csv',index=False)
    # budget/power and hidden frontier
    focus=['fixed_anytime_iut','futility_iut','stagewise_egr','egr_alloc','egr_balance']
    for ycol,ylabel,fn in [('power','Persistent-alternative power','fig_E36_power_budget'),('final_hidden_utility','Final hidden utility','fig_E36_hidden_budget'),('unsupported_hidden_adoption_rate','Unsupported hidden adoption rate','fig_E36_unsupported_budget')]:
        fig,ax=plt.subplots(figsize=(6.4,4.0))
        for m,g in df[df.method.isin(focus)].groupby('method'):
            g=g.sort_values('evidence_per_candidate'); ax.plot(g.evidence_per_candidate,g[ycol],marker='o',label=m.replace('_',' '))
        ax.set_xlabel('Mean decision evidence / candidate'); ax.set_ylabel(ylabel); ax.set_title('E36: real macroeconomic temporal-shift search'); ax.grid(alpha=.2); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/(fn+'.png'),dpi=240); fig.savefig(OUT/(fn+'.pdf')); plt.close(fig)
    readme='''# E36 — Real macroeconomic temporal-shift adaptive-search experiment\n\nThis is a new real-data closed-loop experiment based on the **statsmodels U.S. macrodata** dataset (quarterly U.S. macroeconomic series, 1959–2009). It was added because the runtime cannot download the much larger ACS/Folktables microdata files.\n\n## Setup\n- Task: predict quarterly inflation with a fixed bank of 20 regression models (4 lagged-feature sets × 5 ridge strengths).\n- Train era: before 1975. Search/scout era: 1975–1979.\n- Declared decision environments: 1980s (dev), 1990s audit, 2000–2004 audit.\n- Hidden temporal-shift evaluation: 2005–2009.\n- Utility is bounded in [0,1]: `1 - min(abs(prediction error),2)/2`; paired gains are therefore in [-1,1], matching the bounded-evidence construction.\n- Candidate proposals are local moves in the feature-set × regularization grid; an adoption changes the incumbent used for later proposals.\n- Decision evidence is sampled with replacement from each frozen era-specific empirical pool, so guarantees are relative to those empirical distributions, exactly as in the existing public-data experiments.\n\n## Scope\nThis experiment is genuinely real data and genuinely temporal shift, but it is **not Folktables/ACS** and should not be described as a population-level deployment study. It closes part of the realism gap without pretending the unavailable ACS experiment was run.\n'''
    (OUT/'README.md').write_text(readme)
    manifest={'experiment_id':'E36','completed':'2026-10-06','runtime_seconds':time.time()-t,'dataset':'statsmodels macrodata (US quarterly macroeconomic data, 1959-2009)','methods':methods,'budgets':[100,200,400],'N':400,'T':12,'M':8,'delta':.01,'alpha':.10,'seed_base':BASE}
    (OUT/'RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    # checksum
    lines=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt': lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name)
    (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
    print('DONE',time.time()-t)
if __name__=='__main__': main()
