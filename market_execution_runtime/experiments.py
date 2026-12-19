from engine import *
from scipy.optimize import minimize
from scipy.stats import ttest_1samp


def part1(reps=REPS):
    models=load_models();lowmodels=load_models(price_scale=.1);checks=[];oracle=[];learning=[];stress=[];horizons=[]
    for model in models:
        print('Part 1',model.name,flush=True)
        mu_dp=dp_allocation(model.pi,model.P,model.sigma2);mu_my=dp_allocation(model.pi,model.P,model.sigma2,myopic=True)
        for name,mu in [('On-policy',model.pi),('Uniform',np.full_like(model.pi,1/3)),('Myopic',mu_my),('Oracle DP',mu_dp)]:
            val=model.eif_variance(mu)[0];_,vv=model.values(mu)
            occ=model.initial.copy();active=0.;comp=[]
            for t in range(model.H):
                active+=occ[model.market_states:].sum();occ=np.einsum('s,sa,san->n',occ,mu[t],model.P)
            oracle.append(dict(model=model.name,method=name,EIF_variance=val,cost_bps=-model.initial@vv[0],mean_active_steps=active,unfinished=occ[model.market_states:].sum()))
        # The terminal one-step problem is embedded in the same physical model.
        pi=model.pi[-1];sig=model.sigma2[-1];allocation=floor_allocate(pi,sig)
        for s in range(model.market_states,model.S):
            c=pi[s]**2*sig[s]
            res=minimize(lambda p:np.sum(c/p),pi[s],jac=lambda p:-c/p**2,
              constraints={'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:np.ones(3)},
              bounds=[(.25*v,1) for v in pi[s]],method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
            checks.append(dict(model=model.name,state=s,objective_gap=abs(np.sum(c/allocation[s])-res.fun),
               probability_error=np.max(np.abs(allocation[s]-res.x)),solver_success=res.success))
        s=model.inventory*model.market_states
        save_table('part1_allocation_'+model.name,[dict(action=a,target=pi[s,a],conditional_sd=np.sqrt(sig[s,a]),theory=allocation[s,a]) for a in range(3)])
        for rep in range(reps):
            pilot=sample(model,.5*model.pi+.5/3,max(MS),seed_for(MASTER,'p1',model.name,rep))
            for m in MS:
                qh,mu=compact_empirical_model(model,tuple(x[:m] for x in pilot))
                C=risks(model,np.stack([mu,model.pi,mu_dp]),qh)
                learning.append(dict(model=model.name,rep=rep,m=m,C_learned=C[0],C_on=C[1],C_oracle_design=C[2],
                    EIF_learned=risks(model,mu,model.Q)[0],EIF_on=risks(model,model.pi,model.Q)[0],
                    mse_equal_final=C[0]/800,mse_total6000=C[0]/(6000-m),on_total6000=C[1]/(6000-m),
                    sample_mean_total6000=risks(model,model.pi,np.zeros_like(qh))[0]/6000))
            if (rep+1)%100==0:print(model.name,rep+1,flush=True)
        # Execution slippage is a bounded independent shock, not identified by LOBSTER.
        # Base model keeps original noise. Perturbation adds action-dependent noise
        # with true mean zero; hold original P and pi fixed.
        for volscale in (1.,.1):
          for slip in (0.,1.,4.):
            variant=copy.copy(model if volscale==1. else next(x for x in lowmodels if x.name==model.name))
            variant.sigma2=variant.sigma2.copy()
            q=np.arange(model.S)//model.market_states
            # action-specific execution noise, with zero noise on passive waits after absorption
            adds=(slip*np.array([.1,1.,3.])[None,:]*np.minimum(q[:,None],np.array([1,1,2])[None,:])/model.inventory)**2
            adds[q==0]=0;variant.sigma2+=adds[None]
            dp=dp_allocation(model.pi,model.P,variant.sigma2);my=dp_allocation(model.pi,model.P,variant.sigma2,myopic=True)
            vd=variant.eif_variance(dp)[0];vm=variant.eif_variance(my)[0]
            stress.append(dict(model=model.name,price_move_scale=volscale,slippage_sd=slip,DP=vd,myopic=vm,gain_pct=100*(1-vd/vm),
                myopic_max_ratio=float(np.max(model.pi/my)),DP_max_ratio=float(np.max(model.pi/dp))))
    save_table('part1_oracle',oracle);save_table('part1_one_step_checks',checks);d=save_table('part1_learning_raw',learning)
    save_table('part1_learning',grouped(d,['model','m'],[c for c in d if c not in ['model','m','rep']]))
    save_table('part1_stress',stress)
    return pd.DataFrame(oracle)


def part2(reps=REPS,reference_reps=800):
    models=load_models();rows=[];raw=[];refs=[];identity=[];nrows=[];pop=[]
    for model in models:
        print('Part 2',model.name,flush=True);params,mus=model.candidates();v=model.eif_variance(mus);star=int(v.argmin());nu=.5*model.pi+.5/3
        for rep in range(reps):
            pil=sample(model,nu,max(MS),seed_for(MASTER,'p2',model.name,rep))
            for m in MS:
                qh=fit_values(model,tuple(x[:m] for x in pil));C=risks(model,mus,qh);eps=penalty_many(model.pi,mus,qh-model.Q,model.P,model.initial)
                rows.append(dict(model=model.name,rep=rep,m=m,max_penalty=eps.max(),penalty_on=eps[12],penalty_star=eps[star],
                  max_decomposition_error=np.max(abs(C-v-eps)),max_relative_decomposition_error=np.max(abs(C-v-eps)/(1+abs(C))),scaled_L2_on=eps[12],C_on=C[12]))
                for k in range(25):raw.append(dict(model=model.name,rep=rep,m=m,candidate=k,C=C[k],EIF=v[k],penalty=eps[k]))
                if m==320:
                    for label,fit in [('Fitted',qh),('Zero',np.zeros_like(qh)),('Oracle',model.Q)]:
                        mu=mus[12];truth=risks(model,mu,fit)[0]
                        identity.append(dict(model=model.name,rep=rep,fit=label,exact_bias=mean_dr(model.pi,mu,fit,model.P,model.Rmean,model.initial)-model.v))
                        data=sample(model,mu,max(NS),seed_for(MASTER,'p2final',model.name,rep,label));psi=dr_values(model,data,fit,mu)
                        oraclepsi=dr_values(model,data,model.Q,mu)
                        for n in NS:
                            est=psi[:n].mean();se=psi[:n].std(ddof=1)/np.sqrt(n)
                            nrows.append(dict(model=model.name,rep=rep,fit=label,n=n,bias=est-model.v,raw_mse=(est-model.v)**2,
                               integrated_mse=truth/n,scaled_MSE=truth,scaled_L2=(truth-v[12]),raw_scaled_L2=n*(psi[:n].mean()-oraclepsi[:n].mean())**2,
                               covered=abs(est-model.v)<=1.96*se))
            if (rep+1)%100==0:print(model.name,rep+1,flush=True)
        # Independent evaluator-only pilots for population risks (not selection data).
        for m in MS:
            vals=[]
            for rep in range(reference_reps):
                qh=fit_values(model,sample(model,nu,m,seed_for(MASTER,'reference',model.name,m,rep)))
                C=risks(model,mus,qh);vals.append(C)
            vals=np.array(vals);avg=vals.mean(0);sel=int(avg.argmin())
            for k in range(25):refs.append(dict(model=model.name,m=m,candidate=k,R=avg[k],R_mcse=vals[:,k].std(ddof=1)/np.sqrt(reference_reps),EIF=v[k],reference_reps=reference_reps))
            pop.append(dict(model=model.name,m=m,MSE_min_candidate=sel,EIF_min_candidate=star,selected_EIF_gap=v[sel]-v[star],
                oracle_risk_excess=avg[star]-avg.min(),uniform_integrated_penalty=np.max(avg-v),min_pilot_average=avg.min(),class_EIF_min=v.min(),
                # Max-average and average-max are deliberately distinct.
                mean_max_penalty=np.mean(np.max(vals-v[None],axis=1))))
    d=save_table('part2_risk_raw',rows);save_table('part2_candidate_risks',raw);save_table('pilot_reference',refs)
    save_table('part2_risk',grouped(d,['model','m'],[c for c in d if c not in ['model','m','rep']]))
    d=save_table('part2_n_raw',nrows);save_table('part2_n',grouped(d,['model','fit','n'],[c for c in d if c not in ['model','fit','n','rep']]))
    save_table('part2_identity',identity);return save_table('part2_population',pop)


def part3(reps=REPS):
    models=load_models();rows=[];finals=[];ident=[];bounds=[]
    for model in models:
        print('Part 3',model.name,flush=True);par,mus=model.candidates();eif=model.eif_variance(mus);star=int(eif.argmin());nu=.5*model.pi+.5/3;beta=.7*model.pi+.3/3
        L=float(np.max(model.pi[None]/mus));Lb=float(np.max(model.pi/beta));CQ=model.CQ;CR=np.max(abs(model.reward));Cx=CR+2*CQ
        G=CQ**2+2*CQ*Cx*H+Cx**2*sum((2*(H-t)-1)*L**(t+1) for t in range(H));M=Lb**H*G
        for B in BS:bounds.append(dict(model=model.name,B=B,L=L,Lbeta=Lb,G=G,W=Lb**H,Hoeffding95=M*np.sqrt(2*np.log(50/.05)/B)))
        for rep in range(reps):
            pil=sample(model,nu,max(MS),seed_for(MASTER,'p3pil',model.name,rep));des=sample(model,beta,max(BS),seed_for(MASTER,'p3des',model.name,rep))
            for m in MS:
                qh=fit_values(model,tuple(x[:m] for x in pil));C=risks(model,mus,qh);S=C+model.v**2
                f,naive,omega=contributions(model,des,qh,mus,beta);cs=np.cumsum(f,axis=1);ns=np.cumsum(naive,axis=1)
                for B in BS:
                    sh=cs[:,B-1]/B;k=int(sh.argmin());delta=np.max(abs(sh-S));gap=C[k]-C.min();naivek=int((ns[:,B-1]/B).argmin())
                    assert gap<=2*delta+1e-8
                    rows.append(dict(model=model.name,rep=rep,m=m,B=B,selected=k,delta=delta,C_selected=C[k],C_conditional_min=C.min(),C_on=C[12],
                        regret=gap,EIF_min=eif.min(),EIF_selected=eif[k],penalty_selected=C[k]-eif[k],penalty_star=C[star]-eif[star],
                        max_fit_penalty=np.max(C-eif),C_naive=C[naivek],omega_max=omega[:B].max(),omega_ess=omega[:B].sum()**2/np.sum(omega[:B]**2)))
                    if m==320 and B==640:
                        data=sample(model,mus[k],1600,seed_for(MASTER,'p3final',model.name,rep));psi=dr_values(model,data,qh,mus[k])
                        for n in NS:
                            est=psi[:n].mean();se=psi[:n].std(ddof=1)/np.sqrt(n)
                            finals.append(dict(model=model.name,rep=rep,n=n,bias=est-model.v,raw_mse=(est-model.v)**2,integrated_mse=C[k]/n,
                                 covered=abs(est-model.v)<=1.96*se))
                if m==320:
                    # large independent reference Monte Carlo identity check, block-size 2560
                    for k in [0,12,24]:ident.append(dict(model=model.name,rep=rep,candidate=k,reference_mean=f[k].mean(),true_S=S[k],
                      error=f[k].mean()-S[k],naive_error=naive[k].mean()-S[k]))
            if (rep+1)%100==0:print(model.name,rep+1,flush=True)
    d=save_table('part3_raw',rows);save_table('part3_summary',grouped(d,['model','m','B'],[c for c in d if c not in ['model','m','B','rep','selected']]))
    d=save_table('part3_final_raw',finals);save_table('part3_final',grouped(d,['model','n'],['bias','raw_mse','integrated_mse','covered']))
    d=save_table('part3_identity_raw',ident);save_table('part3_identity',grouped(d,['model','candidate'],['reference_mean','true_S','error','naive_error']))
    save_table('part3_bounds',bounds);return pd.DataFrame(rows)


def part4(reps=REPS):
    rows=[];opts=[];models=load_models();m=320;B=640
    for model in models:
        print('Part 4',model.name,flush=True);nu=.5*model.pi+.5/3;beta=.7*model.pi+.3/3;par,mus=model.candidates()
        samplevar=risks(model,model.pi,np.zeros_like(model.Q))[0]
        for rep in range(reps):
            seed=seed_for(MASTER,'p4',model.name,rep);qh=fit_values(model,sample(model,nu,m,seed_for(seed,'pilot')))
            des=sample(model,beta,B,seed_for(seed,'design'));obj=FastObjective(model,des,qh,beta);theta,opt=select_continuous(obj)
            mu=policy_and_score(model,theta)[0];C=fast_C(model,mu,qh);gridf=contributions(model,des,qh,mus,beta)[0].mean(1)
            kg=int(gridf.argmin());Cg=fast_C(model,mus[kg],qh);on=fast_C(model,model.pi,qh)
            native_rows=native(model,qh,[N-m for N in BUDGETS],.1,seed_for(seed,'native'))
            check=native_rows[BUDGETS[0]-m];frozen_mu=policy_and_score(model,check['checkpoint_theta'])[0];Cf=check['checkpoint_C']
            # Common final sample seeds pair stochastic final-estimator diagnostics.
            data=sample(model,mu,max(BUDGETS)-m-B,seed_for(seed,'final'));psi=dr_values(model,data,qh,mu)
            datag=sample(model,mus[kg],max(BUDGETS)-m-B,seed_for(seed,'gridfinal'));psig=dr_values(model,datag,qh,mus[kg])
            dataf=sample(model,frozen_mu,max(BUDGETS)-m-B,seed_for(seed,'frozen'));psif=dr_values(model,dataf,qh,frozen_mu)
            datao=sample(model,model.pi,max(BUDGETS),seed_for(seed,'on'));psio=dr_values(model,datao,qh,model.pi);ret=datao[2].sum(1)
            opts.append(dict(model=model.name,rep=rep,C_selected=C,C_checkpoint_Hanna=Cf,theta0=theta[0],theta1=theta[1],**opt))
            for N in BUDGETS:
                n=N-m-B;K=N-m;h=native_rows[K]
                items=[('Section7 continuous',C/n,psi[:n].mean(),n,C),('Section7 grid',Cg/n,psig[:n].mean(),n,Cg),
                       ('Hanna frozen',Cf/n,psif[:n].mean(),n,Cf),('On-policy DR',on/K,psio[:K].mean(),K,on),
                       ('On-policy sample mean',samplevar/N,ret[:N].mean(),N,samplevar),
                       ('Hanna native',h['integrated_mse'],h['estimate'],K,h['mean_C'])]
                for method,risk,est,used,cm in items:
                    rows.append(dict(model=model.name,rep=rep,N=N,method=method,m=m,B=B,used=used,integrated_mse=risk,raw_mse=(est-model.v)**2,
                        bias=est-model.v,C=cm,checkpoint_C=Cf))
            if (rep+1)%50==0:
                print(model.name,rep+1,flush=True);save_table('part4_raw',rows);save_table('part4_optimization',opts)
    d=save_table('part4_raw',rows);save_table('part4_summary',grouped(d,['model','N','method'],['used','integrated_mse','raw_mse','bias','C']))
    save_table('part4_optimization',opts);return d
