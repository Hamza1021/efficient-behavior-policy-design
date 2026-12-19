from engine import *
from scipy.stats import beta as beta_distribution

def build_summaries():
    o=pd.read_csv(OUT/'part1_oracle.csv');p=o.pivot(index='model',columns='method',values='EIF_variance')
    p['gain_vs_on_pct']=100*(1-p['Oracle DP']/p['On-policy']);p['gain_vs_myopic_pct']=100*(1-p['Oracle DP']/p['Myopic']);save_table('oracle_comparison',p.reset_index())
    raw=pd.read_csv(OUT/'part1_learning_raw.csv');rows=[]
    for (model,m),g in raw.groupby(['model','m']):
        gain,lo,hi=bootstrap_gain(g.mse_total6000,g.sample_mean_total6000)
        rows.append(dict(model=model,m=m,gain_total6000=gain,lo=lo,hi=hi,gain_equal_final=100*(1-g.C_learned.mean()/g.C_on.mean())))
    save_table('part1_budget_gains',rows)
    r=pd.read_csv(OUT/'part3_raw.csv');ref=pd.read_csv(OUT/'pilot_reference.csv');pop=pd.read_csv(OUT/'part2_population.csv');rows=[]
    for (model,m,B),g in r.groupby(['model','m','B']):
        rr=ref[(ref.model==model)&(ref.m==m)];pr=pop[(pop.model==model)&(pop.m==m)].iloc[0]
        avg=g.C_selected.mean();se=g.C_selected.std(ddof=1)/len(g)**.5
        bad=int((g.C_selected>10*g.C_on).sum());n=len(g)
        lo=0 if bad==0 else beta_distribution.ppf(.025,bad,n-bad+1)
        hi=1 if bad==n else beta_distribution.ppf(.975,bad+1,n-bad)
        rows.append(dict(model=model,m=m,B=B,C_selected=avg,C_selected_mcse=se,conditional_optimum=g.C_conditional_min.mean(),
          pilot_average_optimum=rr.R.min(),pilot_average_optimum_mcse=rr.loc[rr.R.idxmin(),'R_mcse'],EIF_min=g.EIF_min.iloc[0],
          gap_conditional=avg-g.C_conditional_min.mean(),gap_pilot_average=avg-rr.R.min(),gap_EIF=avg-g.EIF_min.iloc[0],
          selection_bound=2*g.delta.mean(),EIF_bound=g.penalty_star.mean()+2*g.delta.mean(),bm_sharper_reference=pr.mean_max_penalty,
          high_risk_selections=bad,high_risk_rate=bad/n,high_risk_lo=lo,high_risk_hi=hi,
          median_C=g.C_selected.median(),q95_C=g.C_selected.quantile(.95),max_C=g.C_selected.max()))
    save_table('part3_benchmarks',rows)
    d=pd.read_csv(OUT/'part4_raw.csv');rows=[]
    for (model,N),g in d.groupby(['model','N']):
        a=g[g.method=='Section7 continuous'].sort_values('rep');h=g[g.method=='Hanna native'].sort_values('rep');fr=g[g.method=='Hanna frozen'].sort_values('rep')
        gain,lo,hi=bootstrap_gain(a.integrated_mse,h.integrated_mse);gc,lc,hc=bootstrap_gain(a.C,fr.C)
        ratio=a.C.mean()/h.C.mean();mult=h.used.iloc[0]/a.used.iloc[0]
        assert np.isclose(a.integrated_mse.mean()/h.integrated_mse.mean(),ratio*mult)
        rows.append(dict(model=model,N=N,checkpoint_gain_pct=gc,checkpoint_lo=lc,checkpoint_hi=hc,MSE_gain_pct=gain,MSE_gain_lo=lo,MSE_gain_hi=hi,
          contribution_ratio=ratio,sample_multiplier=mult,MSE_ratio=ratio*mult,ours_mse=a.integrated_mse.mean(),Hanna_mse=h.integrated_mse.mean()))
    save_table('part4_comparison',rows)
    return pd.DataFrame(rows)
if __name__=='__main__':print(build_summaries().to_string(index=False))
