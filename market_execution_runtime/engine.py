"""Common 96-step execution environment and learning/evaluation tools.
Derived from the uploaded Section7/Hanna notebook; results freshly simulated.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from legacy_core import *
from scipy.stats import t as student_t
import pickle,copy
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
H=96;DT=180/H;REPS=400;MS=(80,320,1280);BS=(160,640,2560);NS=(100,400,800,1600);BUDGETS=(1760,6000,12000)
MASTER=20261013

def save_table(name,rows):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(OUT/(name+'.csv'),index=False);return d

def load_models(rebuild=False,draws=4096,kernel=0,price_scale=1.):
    path=ROOT/'checkpoints'/f'models_{draws}_{kernel}_{price_scale}.pkl'
    if path.exists() and not rebuild:return pickle.loads(path.read_bytes())
    models=[specified_model(H=H,vol_scale=price_scale)]
    models[0].metadata.update(duration_seconds=DT,total_seconds=180)
    cal=json.loads((ROOT/'calibration.json').read_text())['calibration']
    for key,c in sorted(cal.items()):
        print('Building',c['asset'],flush=True)
        # Compress identical finite outcomes; preserves the frozen empirical law.
        nxt,base,term,diag=qr_banks(np.array(c['rates']),np.array(c['marks']),np.array(c['representatives']),
          np.array(c['edges']),np.array(c['reset_prob']),c['queue_cap'],c['spread_bps'],c['move_bps']*price_scale,4,DT,draws,
          seed_for(MASTER,c['asset'],kernel),1.,1.)
        packed=[];S=nxt.shape[0]
        for s in range(S):
            for a in range(3):
                x=np.column_stack((nxt[s,a],np.round(base[s,a],12),np.round(term[s,a],12)))
                uniq,count=np.unique(x,axis=0,return_counts=True);packed.append((uniq,count/draws))
        K=max(len(x[0]) for x in packed)
        ns=np.zeros((S,3,K),np.int16);r=np.zeros((H,S,3,K));p=np.zeros((S,3,K))
        for i,(u,w) in enumerate(packed):
            s,a=divmod(i,3);k=len(w);ns[s,a,:k]=u[:,0];r[:,s,a,:k]=u[:,1];r[-1,s,a,:k]+=u[:,2];p[s,a,:k]=w
        init=np.zeros(S);init[36:]=c['initial_prob']
        meta=dict(duration_seconds=DT,total_seconds=180,kernel_draws=draws,construction_seed=seed_for(MASTER,c['asset'],kernel),
          total_events=int(diag[0]),event_cap_hits=int(diag[1]),depth_cap_hits=int(diag[2]),compressed_outcomes=K,date=c['date'])
        models.append(Model(c['asset'],H,9,4,init,ns,r,p,'LOBSTER-calibrated finite queue-reactive',c['spread_bps'],meta))
    path.write_bytes(pickle.dumps(models));return models

# Stop simulating after liquidation; fill the remaining scheduled slots with
# zero-reward absorbing observations. All policies coincide there.
@njit
def sample_fast(initial,mu,nxt,reward,cdf,n,seed,nm):
    np.random.seed(seed);H=mu.shape[0]
    states=np.zeros((n,H+1),np.int16);acts=np.zeros((n,H),np.int8);rews=np.zeros((n,H));beh=np.ones((n,H))/3
    for i in range(n):
      states[i,0]=pick(initial)
      for t in range(H):
        s=states[i,t]
        if s//nm==0:
            states[i,t+1:]=s
            # Dummy action zero is observationally coarsened; all likelihood
            # ratios and score derivatives equal one/zero, respectively.
            break
        a=pick(mu[t,s]);acts[i,t]=a;beh[i,t]=mu[t,s,a]
        u=np.random.random();lo=0;hi=cdf.shape[-1]-1
        while lo<hi:
            mid=(lo+hi)//2
            if cdf[s,a,mid]<u:lo=mid+1
            else:hi=mid
        k=lo;rews[i,t]=reward[t,s,a,k];states[i,t+1]=nxt[s,a,k]
    return states,acts,rews,beh

def sample(model,mu,n,seed):return sample_fast(model.initial,mu,model.nexts,model.reward,model.cdf,int(n),int(seed),model.market_states)

@njit
def fast_fit(pi,states,actions,rewards,S,nm,CQ):
    H=pi.shape[0];Q=np.zeros((H,S,3));V=np.zeros((H+1,S));n=len(states)
    for t in range(H-1,-1,-1):
        counts=np.zeros((S,3));sums=np.zeros((S,3));pc=np.zeros((S//nm,3));ps=np.zeros((S//nm,3))
        for i in range(n):
            s=states[i,t];a=actions[i,t];y=rewards[i,t]+V[t+1,states[i,t+1]]
            counts[s,a]+=1;sums[s,a]+=y;pc[s//nm,a]+=1;ps[s//nm,a]+=y
        for s in range(nm,S):
            for a in range(3):
                prior=ps[s//nm,a]/pc[s//nm,a] if pc[s//nm,a]>0 else 0.
                Q[t,s,a]=min(CQ,max(-CQ,(sums[s,a]+3*prior)/(counts[s,a]+3)))
                V[t,s]+=pi[t,s,a]*Q[t,s,a]
    return Q

def fit_values(model,data,prior_strength=3.):return fast_fit(model.pi,*data[:3],model.S,model.market_states,model.CQ)

@njit
def risks_many(pi,mus,qh,V,P,Rnext,Rmean,R2,initial,value):
    out=np.empty(len(mus))
    for k in range(len(mus)):out[k]=fast_conditional_mse(pi,mus[k],qh,V,P,Rnext,Rmean,R2,initial,value)
    return out

def risks(model,mus,qh):
    if mus.ndim==3:mus=mus[None]
    return risks_many(model.pi,mus,qh,model.V,model.P,model.Rnext,model.Rmean,model.R2,model.initial,model.v)

@njit
def penalty_many(pi,mus,e,P,initial):
    K=len(mus);H,S,A=pi.shape;out=np.zeros(K)
    for k in range(K):
        F=np.zeros(S)
        for t in range(H-1,-1,-1):
            new=np.zeros(S)
            for s in range(S):
                bar=0.
                for a in range(A):bar+=pi[t,s,a]*e[t,s,a]
                val=-bar*bar
                for a in range(A):
                    fut=0.
                    for j in range(S):fut+=P[s,a,j]*F[j]
                    val+=pi[t,s,a]**2/mus[k,t,s,a]*(e[t,s,a]**2+fut)
                new[s]=val
            F=new
        out[k]=initial@F
    return out

@njit
def f_fast(pi,mus,qh,states,acts,rews,beta):
    K=len(mus);N=len(states);H=pi.shape[0];S=pi.shape[1]
    vh=np.zeros((H+1,S))
    for t in range(H):
        for s in range(S):
            for a in range(3):vh[t,s]+=pi[t,s,a]*qh[t,s,a]
    out=np.zeros((K,N));naive=np.zeros((K,N));omega=np.ones(N)
    for i in range(N):
        v=vh[0,states[i,0]];x=np.zeros(H)
        for t in range(H):
            s=states[i,t];a=acts[i,t];x[t]=rews[i,t]+vh[t+1,states[i,t+1]]-qh[t,s,a]
            omega[i]*=pi[t,s,a]/beta[t,s,a]
        for k in range(K):
            rho=1.;g=v*v;earlier=0.;psi=v
            for t in range(H):
                s=states[i,t];a=acts[i,t];rho*=pi[t,s,a]/mus[k,t,s,a]
                g+=2*v*x[t]+rho*x[t]*x[t]+2*earlier*x[t];earlier+=rho*x[t];psi+=rho*x[t]
            out[k,i]=omega[i]*g;naive[k,i]=psi*psi
    return out,naive,omega

def contributions(model,data,qh,mus,beta):
    if mus.ndim==3:mus=mus[None]
    return f_fast(model.pi,mus,qh,*data[:3],beta)

@njit
def obj_fast(theta,logpi,feature,coeff):
    H,N,_=logpi.shape;value=0.;grad=np.zeros(2)
    for i in range(N):
        rho=1.;prefix=np.zeros(2)
        for t in range(H):
            if coeff[t,i]==0 and np.all(coeff[t:,i]==0):break
            p=np.zeros(3);den=0.
            for a in range(3):
                p[a]=np.exp(logpi[t,i,a]+theta[0]*feature[t,i,a,0]+theta[1]*feature[t,i,a,1]);den+=p[a]
            p/=den;mu=.25*np.exp(logpi[t,i,0])+.75*p[0]
            rho*=np.exp(logpi[t,i,0])/mu
            for d in range(2):
                mean=0.
                for a in range(3):mean+=p[a]*feature[t,i,a,d]
                prefix[d]+=.75*p[0]/mu*(feature[t,i,0,d]-mean)
                grad[d]-=coeff[t,i]*rho*prefix[d]
            value+=coeff[t,i]*rho
    return value/N,grad/N

class FastObjective(DesignObjective):
    def __init__(self,model,data,qh,beta):
        super().__init__(model,data,qh,beta)
        # Permute selected action to position 0; only observed, nonzero tails matter.
        valid=np.flatnonzero(np.any(self.coeff!=0,axis=1));h=int(valid[-1]+1) if len(valid) else 1
        ss=self.ss[:h];aa=self.aa[:h];tt=self.tt[:h]
        z=ss%model.market_states;imb=(z//3-z%3)/2 if model.market_states==9 else (z-1)*.5
        order=(aa[:,:,None]+np.arange(3)[None,None,:])%3
        self.lp=np.ascontiguousarray(np.log(model.pi[tt[:,:,None],ss[:,:,None],order]))
        f0=np.array([-1.,0.,1.])[order]
        self.feat=np.ascontiguousarray(np.stack([f0,imb[:,:,None]*f0],axis=-1))
        self.cf=np.ascontiguousarray(self.coeff[:h])
    def value_gradient(self,theta):return obj_fast(np.asarray(theta,dtype=float),self.lp,self.feat,self.cf)

def mean_se(x):
    x=np.asarray(x);return float(x.mean()),float(x.std(ddof=1)/np.sqrt(len(x)))

def grouped(df,keys,metrics):
    rows=[]
    for key,g in df.groupby(keys,sort=False):
        if not isinstance(key,tuple):key=(key,)
        row=dict(zip(keys,key));row['repetitions']=len(g)
        for metric in metrics:
            avg,se=mean_se(g[metric]);row[metric]=avg;row[metric+'_mcse']=se
        rows.append(row)
    return pd.DataFrame(rows)

def bootstrap_gain(a,b,seed=9901):
    a=np.asarray(a);b=np.asarray(b);rng=np.random.default_rng(seed);idx=rng.integers(len(a),size=(3000,len(a)))
    p=100*(1-a[idx].mean(1)/b[idx].mean(1));return 100*(1-a.mean()/b.mean()),*np.quantile(p,[.025,.975])

def compact_empirical_model(model,data):
    """Stationary empirical joint transition/reward model learned only from pilot.
    All scheduled observations are used. One zero-reward self-loop pseudocount
    regularizes each state/action; no oracle value/risk enters learning.
    """
    st,ac,re,_=data;S=model.S;H=model.H
    # Pool nonterminal increments over time; fit terminal rewards separately.
    counts=np.ones((S,3));P=np.zeros((S,3,S));Rm=np.zeros((S,3));R2=np.zeros((S,3));Rn=np.zeros((S,3,S))
    for s in range(S):P[s,:,s]=1
    sf=st[:,:-2].ravel();af=ac[:,:-1].ravel();nf=st[:,1:-1].ravel();rf=re[:,:-1].ravel()
    np.add.at(counts,(sf,af),1);np.add.at(P,(sf,af,nf),1);np.add.at(Rm,(sf,af),rf);np.add.at(R2,(sf,af),rf*rf);np.add.at(Rn,(sf,af,nf),rf)
    P/=counts[:,:,None];Rm/=counts;R2/=counts;Rn/=counts[:,:,None]
    Q=np.zeros_like(model.Q);V=np.zeros_like(model.V);sig=np.zeros_like(Q)
    ct=np.ones((S,3));rt=np.zeros((S,3));r2t=np.zeros((S,3))
    np.add.at(ct,(st[:,-2],ac[:,-1]),1)
    np.add.at(rt,(st[:,-2],ac[:,-1]),re[:,-1])
    np.add.at(r2t,(st[:,-2],ac[:,-1]),re[:,-1]**2)
    rt/=ct;r2t/=ct
    for t in range(H-1,-1,-1):
        rm=Rm if t<H-1 else rt
        r2=R2 if t<H-1 else r2t
        rn=Rn if t<H-1 else np.zeros_like(Rn)
        pt=P if t<H-1 else P
        Q[t]=rm+np.einsum('san,n->sa',pt,V[t+1]);V[t]=(model.pi[t]*Q[t]).sum(-1)
        sig[t]=np.maximum(0,r2+2*np.einsum('san,n->sa',rn,V[t+1])+np.einsum('san,n->sa',pt,V[t+1]**2)-Q[t]**2)
    mu=dp_allocation(model.pi,P,sig,.25)
    return Q,mu

@njit
def floor_allocate(pi,D,floor=.25):
    S,A=pi.shape;mu=np.zeros((S,A))
    for s in range(S):
        root=pi[s]*np.sqrt(np.maximum(D[s],0));low=0.;high=1.
        if root.sum()<1e-14:mu[s]=pi[s];continue
        for _ in range(70):
            if np.maximum(floor*pi[s],high*root).sum()>=1:break
            high*=2
        for _ in range(70):
            mid=(low+high)/2
            if np.maximum(floor*pi[s],mid*root).sum()<1:low=mid
            else:high=mid
        mu[s]=np.maximum(floor*pi[s],high*root);mu[s]/=mu[s].sum()
    return mu

@njit
def dp_allocation(pi,P,sig,floor=.25,myopic=False):
    H,S,A=pi.shape;F=np.zeros(S);mu=np.zeros_like(pi)
    for t in range(H-1,-1,-1):
        future=np.zeros((S,A))
        for s in range(S):
            for a in range(A):
                for j in range(S):future[s,a]+=P[s,a,j]*F[j]
        D=sig[t] if myopic else sig[t]+future
        mu[t]=floor_allocate(pi[t],D,floor)
        F=np.sum(pi[t]**2/mu[t]*(sig[t]+future),axis=-1)
    return mu

@njit
def mean_dr(pi,mu,qh,P,Rmean,initial):
    H,S,A=pi.shape;mean=np.zeros(S)
    for t in range(H-1,-1,-1):
        v=(pi[t]*qh[t]).sum(-1);new=v.copy()
        for s in range(S):
            for a in range(A):
                future=0.
                for j in range(S):future+=P[s,a,j]*mean[j]
                new[s]+=mu[t,s,a]*(pi[t,s,a]/mu[t,s,a])*(Rmean[t,s,a]+future-qh[t,s,a])
        mean=new
    return initial@mean

def active_slice(model,data):
    active=data[0][:,:-1]//model.market_states>0
    idx=np.flatnonzero(active.any(0));h=int(idx[-1]+1) if len(idx) else 1
    return (data[0][:,:h+1],data[1][:,:h],data[2][:,:h],data[3][:,:h])

# Shorten only deterministic zero tails in observed criterion contributions.
_original_contributions=contributions
def contributions(model,data,qh,mus,beta):
    if mus.ndim==3:mus=mus[None]
    short=active_slice(model,data);h=short[1].shape[1]
    return f_fast(model.pi[:h],mus[:,:h],qh[:h],*short[:3],beta[:h])

def hanna_gradient(model,data,qh,mu,score):
    states,acts,r,_=active_slice(model,data);n=len(states);hh=acts.shape[1]
    vh=np.zeros((model.H+1,model.S));vh[:-1]=(model.pi*qh).sum(-1)
    psi=vh[0,states[:,0]].copy();rho=np.ones(n);prefix=np.zeros((n,2));deriv=np.zeros((n,2))
    for t in range(hh):
        s=states[:,t];a=acts[:,t];prefix+=score[t,s,a];rho*=model.pi[t,s,a]/mu[t,s,a]
        dx=rho*(r[:,t]+vh[t+1,states[:,t+1]]-qh[t,s,a]);psi+=dx;deriv-=dx[:,None]*prefix
    return psi,psi[:,None]**2*prefix+2*psi[:,None]*deriv

def native(model,qh,total_online,alpha,seed,checkpoint=640,batch=80):
    theta=np.zeros(2);k=0;sumpsi=0.;sumvar=0.;rows={};checkpoint_C=np.nan;checkpoint_theta=None
    while k<max(total_online):
        bound=min(v for v in [*total_online,checkpoint,max(total_online)] if v>k)
        b=min(batch,bound-k);mu,score=policy_and_score(model,theta);C=fast_C(model,mu,qh)
        psi,grad=hanna_gradient(model,sample(model,mu,b,seed_for(seed,k)),qh,mu,score)
        sumpsi+=psi.sum();sumvar+=b*C;k+=b;g=grad.mean(0);norm=np.linalg.norm(g)
        if norm>1e-14:theta=np.clip(theta-alpha*g/norm,-1,1)
        if k==checkpoint:
            checkpoint_theta=theta.copy();checkpoint_C=fast_C(model,policy_and_score(model,theta)[0],qh)
        if k in total_online:rows[k]=dict(estimate=sumpsi/k,raw_mse=(sumpsi/k-model.v)**2,
            bias=sumpsi/k-model.v,integrated_mse=sumvar/k**2,mean_C=sumvar/k,checkpoint_C=checkpoint_C,
            checkpoint_theta=checkpoint_theta.copy(),used=k)
    return rows
