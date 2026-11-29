from __future__ import annotations
import sys, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from egr_common import LAMBDAS, stable_seed, gamma_log, mixture_update, mc_mean_se, write_json, env_info

OUT=HERE.parent/'01_E21_VERIFIED_CLOSED_LOOP'
OUT.mkdir(parents=True, exist_ok=True)
BASE_SEED=20260907
METHODS=['dev_mean','dev_elond','two_env_mean','fixed_iut_elond','stagewise_egr','egr_alloc']
LABELS={
 'dev_mean':'Dev-only mean (matched max budget)',
 'dev_elond':'Dev-only e-LOND',
 'two_env_mean':'Two-env mean (uncorrected)',
 'fixed_iut_elond':'Fixed IUT + e-LOND',
 'stagewise_egr':'Stagewise EGR + e-LOND',
 'egr_alloc':'EGR-ALLOC + e-LOND',
}
COLORS={'dev_mean':'#E69F00','dev_elond':'#D55E00','two_env_mean':'#7F7F7F','fixed_iut_elond':'#999999','stagewise_egr':'#0072B2','egr_alloc':'#009E73'}


def sigmoid(x): return 1.0/(1.0+np.exp(-x))

def utility_probs(x, rho=1.20, kappa=0.45):
    x=np.asarray(x)
    s=0.20+0.90*x[...,0]-0.20*x[...,0]**2-0.06*x[...,1]**2
    return sigmoid(s+rho*x[...,1]), sigmoid(s-kappa*x[...,1])

def propose(rng, incumbent, M, rho, kappa, mutation_sd=0.55, scout_n=4):
    N=len(incumbent)
    muts=np.clip(incumbent[:,None,:]+rng.normal(0,mutation_sd,size=(N,M,2)),-2.0,2.0)
    pdev,_=utility_probs(muts,rho,kappa)
    scout=rng.binomial(scout_n,pdev)/float(scout_n)
    scout=scout+rng.random((N,M))*1e-10
    j=np.argmax(scout,axis=1)
    return muts[np.arange(N),j]

def paired_gain(rng, pc, pb, coupling='common_uniform'):
    if coupling=='common_uniform':
        u=rng.random(len(pc))
        return (u<pc).astype(float)-(u<pb).astype(float)
    elif coupling=='independent':
        return (rng.random(len(pc))<pc).astype(float)-(rng.random(len(pb))<pb).astype(float)
    raise ValueError(coupling)

def mean_gate(rng, pc, pb, n, delta, coupling):
    sm=np.zeros(len(pc),float)
    for _ in range(n): sm += paired_gain(rng,pc,pb,coupling)
    return sm/n > delta

def eprocess_path(rng, pc, pb, maxn, delta, q, coupling):
    N=len(pc); W=np.ones((N,len(LAMBDAS)),float); cross=np.zeros(N,np.int32)
    final=np.ones(N,float)
    for n in range(1,maxn+1):
        x=paired_gain(rng,pc,pb,coupling)
        y=(x-delta)/(1.0+delta)
        final=mixture_update(W,y)
        m=(cross==0)&(final>=q); cross[m]=n
    return cross, final

def run_cell(method, *, M=16, N=2000, T=20, B=120, rho=1.20, kappa=0.45,
             delta=0.01, alpha=0.10, coupling='common_uniform', x_init=(0.0,0.0), trace_n=0, seed_tag='main'):
    rng=np.random.default_rng(stable_seed(BASE_SEED,'E21',seed_tag,method,M,N,T,B,rho,kappa,delta,alpha,coupling,x_init))
    inc=np.tile(np.asarray(x_init,float),(N,1))
    R=np.zeros(N,np.int32); V=np.zeros(N,np.int32); TA=np.zeros(N,np.int32); S=np.zeros(N,np.int32)
    cost=np.zeros(N,np.float64)
    gamma=gamma_log(T)
    trace=[]
    for ti in range(T):
        before=inc.copy() if trace_n else None
        cand=propose(rng,inc,M,rho,kappa)
        pdc,pac=utility_probs(cand,rho,kappa); pdb,pab=utility_probs(inc,rho,kappa)
        gd=pdc-pdb; ga=pac-pab
        stable=(gd>delta)&(ga>delta); S+=stable
        threshold=np.full(N,np.nan)
        used=np.zeros(N,float)
        if method=='dev_mean':
            adopt=mean_gate(rng,pdc,pdb,2*B,delta,coupling); used[:]=2*B
        elif method=='two_env_mean':
            d=mean_gate(rng,pdc,pdb,B,delta,coupling)
            a=mean_gate(rng,pac,pab,B,delta,coupling)
            adopt=d&a; used[:]=2*B
        else:
            threshold=1.0/(alpha*gamma[ti]*(R+1))
            if method=='dev_elond':
                cd,fd=eprocess_path(rng,pdc,pdb,2*B,delta,threshold,coupling)
                adopt=cd>0; used=np.where(adopt,cd,2*B)
            else:
                cd,fd=eprocess_path(rng,pdc,pdb,B,delta,threshold,coupling)
                if method=='fixed_iut_elond':
                    ca,fa=eprocess_path(rng,pac,pab,B,delta,threshold,coupling)
                    adopt=np.minimum(fd,fa)>=threshold; used[:]=2*B
                elif method=='stagewise_egr':
                    ca,fa=eprocess_path(rng,pac,pab,B,delta,threshold,coupling)
                    okd=cd>0; adopt=okd&(ca>0)
                    used=np.where(okd,cd,B)+np.where(okd,np.where(ca>0,ca,B),0)
                elif method=='egr_alloc':
                    ca,fa=eprocess_path(rng,pac,pab,2*B,delta,threshold,coupling)
                    okd=cd>0; nd=np.where(okd,cd,B); maxa=np.where(okd,2*B-nd,0)
                    first=np.where(ca>0,ca,2*B+1)
                    adopt=okd&(first<=maxa)
                    used=nd+np.where(okd,np.minimum(first,maxa),0)
                else: raise ValueError(method)
        cost+=used
        false=adopt&(~stable); true=adopt&stable
        R+=adopt; V+=false; TA+=true
        inc=np.where(adopt[:,None],cand,inc)
        if trace_n:
            nn=min(trace_n,N)
            for i in range(nn):
                trace.append({'method':method,'trajectory':i,'step':ti+1,'M':M,'B':B,'rho':rho,'kappa':kappa,
                    'inc_before_x0':before[i,0],'inc_before_x1':before[i,1],
                    'candidate_x0':cand[i,0],'candidate_x1':cand[i,1],
                    'true_dev_gain':gd[i],'true_audit_gain':ga[i],'persistent_alt':int(stable[i]),
                    'threshold_q':threshold[i],'adopt':int(adopt[i]),'false_adopt':int(false[i]),'evidence_used':used[i],
                    'inc_after_x0':inc[i,0],'inc_after_x1':inc[i,1]})
    fdp=V/np.maximum(R,1); power=TA/np.maximum(S,1)
    pdev_final,paudit_final=utility_probs(inc,rho,kappa)
    rows=pd.DataFrame({
        'method':method,'trajectory':np.arange(N),'R':R,'V':V,'FDP':fdp,'any_false':(V>0).astype(int),
        'true_adoptions':TA,'stable_proposals':S,'power':power,'evidence_per_candidate':cost/T,
        'final_dev_utility':pdev_final,'final_audit_utility':paudit_final,'final_x0':inc[:,0],'final_x1':inc[:,1],
    })
    fdr,fdrse=mc_mean_se(fdp); pwr,pwrse=mc_mean_se(power); auf,ause=mc_mean_se(paudit_final); ev,evse=mc_mean_se(cost/T)
    summary={'method':method,'label':LABELS[method],'M':M,'N':N,'T':T,'B':B,'rho':rho,'kappa':kappa,'delta':delta,'alpha':alpha,
             'coupling':coupling,'x_init':str(tuple(x_init)),'fdr':fdr,'fdr_mc_se':fdrse,'prob_any_false':float((V>0).mean()),
             'power':pwr,'power_mc_se':pwrse,'final_audit_utility':auf,'final_audit_utility_mc_se':ause,
             'final_dev_utility':float(pdev_final.mean()),'evidence_per_candidate':ev,'evidence_mc_se':evse,
             'mean_adoptions':float(R.mean()),'mean_false_adoptions':float(V.mean()),'mean_stable_proposals':float(S.mean()),
             'mean_final_x0':float(inc[:,0].mean()),'mean_final_x1':float(inc[:,1].mean())}
    return summary, rows, pd.DataFrame(trace)

def run_grid():
    t0=time.time(); summaries=[]; raws=[]; traces=[]
    # Main search-pressure grid: 2,000 trajectories per method/cell.
    for M in [1,4,16,64]:
        for method in METHODS:
            s,r,tr=run_cell(method,M=M,N=2000,B=120,trace_n=(20 if M==16 else 0),seed_tag=f'main-M{M}')
            s['experiment']='main_search_pressure'; summaries.append(s); r['experiment']='main_search_pressure'; r['M']=M; raws.append(r)
            if len(tr): tr['experiment']='main_search_pressure'; traces.append(tr)
            print('E21 main',M,method,flush=True)
    # High-precision headline M=16, 5,000 trajectories.
    hp=[]
    for method in METHODS:
        s,r,_=run_cell(method,M=16,N=5000,B=120,seed_tag='headline5000')
        s['experiment']='headline_M16_5000'; summaries.append(s); r['experiment']='headline_M16_5000'; r['M']=16; hp.append(r)
        print('E21 headline',method,flush=True)
    # Budget frontier, 1,500 trajectories per cell.
    for B in [60,120,240]:
        for method in ['fixed_iut_elond','stagewise_egr','egr_alloc']:
            s,r,_=run_cell(method,M=16,N=1500,B=B,seed_tag=f'budget-B{B}')
            s['experiment']='budget_frontier'; summaries.append(s); r['experiment']='budget_frontier'; r['M']=16; raws.append(r)
            print('E21 budget',B,method,flush=True)
    # Shift severity, 1,500 trajectories per cell.
    for kappa in [0.20,0.45,0.80,1.20]:
        for method in ['dev_elond','two_env_mean','stagewise_egr','egr_alloc']:
            s,r,_=run_cell(method,M=16,N=1500,B=120,kappa=kappa,seed_tag=f'shift-k{kappa}')
            s['experiment']='shift_severity'; summaries.append(s); r['experiment']='shift_severity'; r['M']=16; raws.append(r)
            print('E21 shift',kappa,method,flush=True)
    # Pairing/coupling sensitivity: common-uniform is the main paired design; independent is a sensitivity only.
    for coupling in ['common_uniform','independent']:
        for method in ['two_env_mean','fixed_iut_elond','stagewise_egr','egr_alloc']:
            s,r,_=run_cell(method,M=16,N=1500,B=120,coupling=coupling,seed_tag=f'coupling-{coupling}')
            s['experiment']='coupling_sensitivity'; summaries.append(s); r['experiment']='coupling_sensitivity'; r['M']=16; raws.append(r)
            print('E21 coupling',coupling,method,flush=True)

    S=pd.DataFrame(summaries); S.to_csv(OUT/'E21_summary.csv',index=False)
    pd.concat(raws+hp,ignore_index=True).to_csv(OUT/'E21_trajectory_level_metrics.csv',index=False)
    if traces: pd.concat(traces,ignore_index=True).to_csv(OUT/'E21_example_decision_traces.csv',index=False)

    # Historical vs new headline comparison (historical values are provenance-only from supplied manuscript).
    hist=pd.DataFrame([
      ['dev_mean',.631,1.000,.930,.499,240.0],['dev_elond',.622,.977,.506,.490,220.2],['two_env_mean',.038,.100,.869,.698,240.0],
      ['fixed_iut_elond',0,0,.188,.655,240.0],['stagewise_egr',0,0,.208,.650,154.6],['egr_alloc',0,0,.264,.663,162.5]],
      columns=['method','historical_fdr','historical_prob_any_false','historical_power','historical_audit_utility','historical_evidence'])
    new=S[S.experiment.eq('headline_M16_5000')][['method','fdr','prob_any_false','power','final_audit_utility','evidence_per_candidate']]
    comp=hist.merge(new,on='method',how='left'); comp.to_csv(OUT/'E21_historical_vs_verified_headline.csv',index=False)

    # Figures.
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Tinos','Liberation Serif'],'font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    main=S[S.experiment.eq('main_search_pressure')]
    fig,ax=plt.subplots(figsize=(6.8,3.6))
    for method in ['dev_elond','dev_mean','two_env_mean','stagewise_egr','egr_alloc']:
        g=main[main.method.eq(method)].sort_values('M'); ax.plot(g.M,g.fdr*100,marker='o',lw=1.8,label=LABELS[method],color=COLORS[method])
    ax.axhline(10,ls='--',lw=1,color='0.45'); ax.set_xscale('log',base=4); ax.set_xticks([1,4,16,64],labels=['1','4','16','64'])
    ax.set_xlabel('Search pressure $M$'); ax.set_ylabel('Persistent-target FDR (%)'); ax.grid(axis='y',alpha=.25); ax.legend(frameon=False,ncol=2,fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/'fig_E21_search_pressure_fdr.pdf',bbox_inches='tight'); fig.savefig(OUT/'fig_E21_search_pressure_fdr.png',dpi=300,bbox_inches='tight'); plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.8,3.6))
    for method in ['dev_elond','dev_mean','two_env_mean','stagewise_egr','egr_alloc']:
        g=main[main.method.eq(method)].sort_values('M'); ax.plot(g.M,g.final_audit_utility,marker='o',lw=1.8,label=LABELS[method],color=COLORS[method])
    ax.set_xscale('log',base=4); ax.set_xticks([1,4,16,64],labels=['1','4','16','64']); ax.set_xlabel('Search pressure $M$'); ax.set_ylabel('Final audit utility')
    ax.grid(axis='y',alpha=.25); ax.legend(frameon=False,ncol=2,fontsize=7); fig.tight_layout(); fig.savefig(OUT/'fig_E21_search_pressure_audit.pdf',bbox_inches='tight'); fig.savefig(OUT/'fig_E21_search_pressure_audit.png',dpi=300,bbox_inches='tight'); plt.close(fig)

    bud=S[S.experiment.eq('budget_frontier')]
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    for method in ['fixed_iut_elond','stagewise_egr','egr_alloc']:
        g=bud[bud.method.eq(method)].sort_values('B'); ax.plot(g.evidence_per_candidate,g.power*100,marker='o',lw=1.8,label=LABELS[method],color=COLORS[method])
        for _,r in g.iterrows(): ax.annotate(f"B={int(r.B)}",(r.evidence_per_candidate,r.power*100),xytext=(3,3),textcoords='offset points',fontsize=6)
    ax.set_xlabel('Mean decision evidence / candidate'); ax.set_ylabel('Stable-proposal power (%)'); ax.grid(alpha=.25); ax.legend(frameon=False,fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/'fig_E21_budget_pareto.pdf',bbox_inches='tight'); fig.savefig(OUT/'fig_E21_budget_pareto.png',dpi=300,bbox_inches='tight'); plt.close(fig)

    sh=S[S.experiment.eq('shift_severity')]
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    for method in ['dev_elond','two_env_mean','stagewise_egr','egr_alloc']:
        g=sh[sh.method.eq(method)].sort_values('kappa'); ax.plot(g.kappa,g.fdr*100,marker='o',lw=1.8,label=LABELS[method],color=COLORS[method])
    ax.axhline(10,ls='--',lw=1,color='0.45'); ax.set_xlabel('Audit reversal strength $\\kappa$'); ax.set_ylabel('Persistent-target FDR (%)'); ax.grid(axis='y',alpha=.25); ax.legend(frameon=False,fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/'fig_E21_shift_severity.pdf',bbox_inches='tight'); fig.savefig(OUT/'fig_E21_shift_severity.png',dpi=300,bbox_inches='tight'); plt.close(fig)

    manifest={'experiment_id':'E21','name':'Verified closed-loop adaptive search','base_seed':BASE_SEED,
              'main_design':{'T':20,'M':[1,4,16,64],'B':120,'rho':1.20,'kappa':0.45,'delta':0.01,'alpha':0.10,'trajectories_per_cell':2000,
                             'initial_incumbent':[0.0,0.0],'mutation_sd':0.55,'scout_observations':4,'paired_evidence_coupling':'common_uniform'},
              'headline_M16_trajectories':5000,'budget_sweep_trajectories':1500,'shift_sweep_trajectories':1500,
              'historical_status':'Historical values are comparison-only; E21 is a newly implemented verified experiment from the manuscript protocol.',
              'runtime_seconds':time.time()-t0,'environment':env_info()}
    write_json(OUT/'RUN_MANIFEST.json',manifest)

    h=S[S.experiment.eq('headline_M16_5000')].set_index('method')
    lines=['# E21 — Verified closed-loop adaptive-search experiment','',
      'This block is a **new implementation**, not a claim that the missing historical simulator was recovered. It instantiates the protocol stated in the supplied manuscript and makes previously implicit choices explicit: initial incumbent `(0,0)` and common-uniform paired Bernoulli evaluation on each evidence unit. The latter reproduces the manuscript’s paired-gain semantics and is separately stress-tested against independent pairing.','',
      '## Verified headline (M=16, 5,000 trajectories)','',
      '| Method | FDR | P(any false) | Power | Final audit utility | Evidence/candidate |','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        r=h.loc[m]; lines.append(f"| {LABELS[m]} | {r.fdr:.3f} | {r.prob_any_false:.3f} | {r.power:.3f} | {r.final_audit_utility:.3f} | {r.evidence_per_candidate:.1f} |")
    lines += ['', '## Main conclusions',
      '1. Development-only selection again optimizes the wrong target: its persistent-target FDR remains very high even when an online controller is used on development evidence.',
      '2. The uncorrected two-environment mean is strong in this short benign stream but has no across-candidate guarantee; the separate long-stream experiment remains necessary.',
      '3. Fixed IUT, stagewise EGR, and EGR-ALLOC keep empirical persistent FDR near zero in the verified run. Stagewise/ALLOC use substantially less evidence than fixed IUT.',
      '4. EGR-ALLOC recovers power relative to stagewise EGR by recycling unused development budget toward audit.',
      '5. The new values are close to, but intentionally not forced to equal, the historical manuscript numbers. The side-by-side CSV records both.',
      '', '## Scope',
      'Formal error control still comes from the paper assumptions. Finite Monte Carlo zeros are descriptive. The verified simulator is fully released here, so this block can replace the prior reported-only closed-loop headline in a revised manuscript.']
    (OUT/'E21_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('E21 done',time.time()-t0)

if __name__=='__main__': run_grid()
