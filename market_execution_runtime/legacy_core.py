"""Two execution environments and an exact evaluator for their frozen finite laws."""

from dataclasses import dataclass

import numpy as np

from scipy.special import softmax

from numba import njit

@njit
def pick(p):
    u=np.random.random(); c=0.
    for j in range(len(p)):
        c+=p[j]
        if u<c: return j
    return len(p)-1

@njit
def qbin(q,edges):
    return int(q>=edges[0])+int(q>=edges[1])

@njit
def qr_banks(rates,marks,reps,edges,reset,cap,spread,move,initial_inventory,
             duration,draws,seed,impact_scale=1.0,queue_priority=1.0,no_trader=False):
    np.random.seed(seed)
    nm=9; ns=(initial_inventory+1)*nm
    nexts=np.zeros((ns,3,draws),np.int16)
    rewards=np.zeros((ns,3,draws)); forced=np.zeros((ns,3,draws))
    events_total=0; event_capped=0; depth_capped=0
    fee=.05 # assumed bps per aggressively executed share
    for s in range(ns):
      q0=s//nm; z=s%nm
      for a in range(3):
       for b in range(draws):
        if q0==0:
            nexts[s,a,b]=s; continue
        qb=float(reps[z,0]); qa=float(reps[z,1]); q=q0; cost=0.; midmove=0.
        passive=(a==0) and not no_trader; ahead=int(round(qb*queue_priority))
        if no_trader: pass
        elif passive: qb+=1
        else:
          for unit in range(min(a,q)):
            cost+=spread/2+fee; q-=1
            qa-=impact_scale
            if qa<=0:
              cost+=q*move; midmove+=move
              zz=pick(reset[0]); qb=float(reps[zz,0]); qa=float(reps[zz,1])
        elapsed=0.; count=0
        while elapsed<duration and count<2048:
          zz=qbin(qb,edges[0])*3+qbin(qa,edges[1])
          lam=rates[zz]; total=lam.sum()
          if total<=0: break
          elapsed+=np.random.exponential(1/total)
          if elapsed>duration: break
          event=pick(lam/total); count+=1
          direction=0
          if event<6:
            amount=float(marks[event,np.random.randint(marks.shape[1])])
            if event==0: qb+=amount
            elif event==3: qa+=amount
            elif event==1:
              amount=min(amount,max(0.,qb-(1. if passive else 0.)))
              if passive:
                p=min(1.,ahead/max(qb-1.,1.))
                ahead=max(0,ahead-np.random.binomial(int(amount),p))
              qb-=amount
            elif event==2:
              if passive:
                if amount>ahead:
                  q-=1; cost-=spread/2; passive=False
                else: ahead-=int(amount)
              qb-=amount
            elif event in (4,5): qa-=amount
            if qb<=0: direction=-1
            elif qa<=0: direction=1
          else: direction=1 if event==6 else -1
          if direction!=0:
            # Protect bounded-reward assumptions: finite event cap and queue cap.
            cost+=q*direction*move; midmove+=direction*move
            passive=False # cancel any unfilled passive order at a mid-price move
            zz=pick(reset[0 if direction==1 else 1])
            qb=float(reps[zz,0]); qa=float(reps[zz,1])
          if qb>cap or qa>cap: depth_capped+=1
          qb=min(float(cap),qb); qa=min(float(cap),qa)
        events_total+=count
        if count==2048: event_capped+=1
        if passive: qb=max(1.,qb-1) # cancel outstanding order at the decision boundary
        zz=qbin(qb,edges[0])*3+qbin(qa,edges[1])
        nexts[s,a,b]=q*nm+zz
        rewards[s,a,b]=-cost/initial_inventory
        # Forced completion pays quoted half-spread, fees, and a small assumed walk cost.
        forced[s,a,b]=-(q*(spread/2+fee)+impact_scale*.15*move*q*max(q-1,0))/initial_inventory
    return nexts,rewards,forced,np.array([events_total,event_capped,depth_capped])

@dataclass
class Model:
    name:str
    H:int
    market_states:int
    inventory:int
    initial:np.ndarray
    nexts:np.ndarray
    reward:np.ndarray
    prob:np.ndarray
    source:str
    spread:float
    metadata:dict

    def __post_init__(self):
        self.S=self.nexts.shape[0]; self.A=3
        assert np.allclose(self.prob.sum(-1),1)
        self.P=np.zeros((self.S,3,self.S))
        self.Rnext=np.zeros((self.H,self.S,3,self.S))
        self.Rmean=np.sum(self.reward*self.prob[None],axis=-1)
        self.R2=np.sum(self.reward**2*self.prob[None],axis=-1)
        for s in range(self.S):
            for a in range(3):
                self.P[s,a]=np.bincount(self.nexts[s,a],weights=self.prob[s,a],minlength=self.S)
                for t in range(self.H):
                    self.Rnext[t,s,a]=np.bincount(self.nexts[s,a],weights=self.prob[s,a]*self.reward[t,s,a],minlength=self.S)
        self.cdf=np.cumsum(self.prob,axis=-1); self.cdf[:,:,-1]=1.
        self.pi=self.target()
        self.Q,self.V=self.values(self.pi)
        self.v=float(self.initial@self.V[0])
        self.CQ=float(np.max(np.abs(self.reward))*self.H)
        self.sigma2=np.empty((self.H,self.S,3))
        for t in range(self.H):
            d=self.reward[t]+self.V[t+1,self.nexts]-self.Q[t,:,:,None]
            self.sigma2[t]=np.sum(self.prob*d*d,axis=-1)
        self.target_dist=np.zeros((self.H+1,self.S));self.target_dist[0]=self.initial
        for t in range(self.H):
            self.target_dist[t+1]=np.einsum('s,sa,san->n',self.target_dist[t],self.pi[t],self.P)

    def target(self):
        mu=np.empty((self.H,self.S,3));q=np.arange(self.S)//self.market_states
        z=np.arange(self.S)%self.market_states
        imb=((z//3-z%3)/2) if self.market_states==9 else (z-1)*.5
        for t in range(self.H):
            urgency=q/max(self.H-t,1)
            score=np.column_stack([.8-.6*urgency-.25*imb, .4+.25*urgency,
                                   -.6+.8*urgency+.25*imb])
            mu[t]=.18/3+.82*softmax(score,axis=-1)
            mu[t,q==0]=1/3
        return mu

    def candidates(self, parameters=None, floor=.25):
        if parameters is None: parameters=np.array([(x,y) for x in [-1,-.5,0,.5,1] for y in [-1,-.5,0,.5,1]])
        z=np.arange(self.S)%self.market_states
        imb=((z//3-z%3)/2) if self.market_states==9 else (z-1)*.5
        feature=np.array([-1.,0.,1.])
        logits=np.log(self.pi)[None]+parameters[:,0,None,None,None]*feature[None,None,None,:]
        logits=logits+parameters[:,1,None,None,None]*imb[None,None,:,None]*feature[None,None,None,:]
        mus=floor*self.pi[None]+(1-floor)*softmax(logits,axis=-1)
        mus[:,:,np.arange(self.S)//self.market_states==0]=1/3
        return np.array(parameters),mus

    def values(self,mu):
        V=np.zeros((self.H+1,self.S));Q=np.zeros((self.H,self.S,3))
        for t in range(self.H-1,-1,-1):
            Q[t]=self.Rmean[t]+np.einsum('san,n->sa',self.P,V[t+1])
            V[t]=np.sum(mu[t]*Q[t],axis=-1)
        return Q,V

    def moments(self,mus,Qhat):
        if mus.ndim==3: mus=mus[None]
        VH=np.sum(self.pi*Qhat,axis=-1)
        second=np.zeros((len(mus),self.S))
        for t in range(self.H-1,-1,-1):
            # E[(R + DR_next - Qhat)^2 | s,a], using E DR_next = true V_next.
            term=np.einsum('san,kn->ksa',self.P,second,optimize=True)
            term+=self.R2[t][None]-2*Qhat[t][None]*self.Rmean[t][None]+Qhat[t][None]**2
            term+=2*np.einsum('san,n->sa',self.Rnext[t],self.V[t+1])[None]
            term-=2*Qhat[t][None]*np.einsum('san,n->sa',self.P,self.V[t+1])[None]
            second=2*VH[t][None]*self.V[t][None]-VH[t][None]**2+np.sum(self.pi[t][None]**2/mus[:,t]*term,axis=-1)
        S=second@self.initial
        return S,S-self.v**2

    def eif_variance(self,mus):
        if mus.ndim==3: mus=mus[None]
        F=np.zeros((len(mus),self.S))
        for t in range(self.H-1,-1,-1):
            D=self.sigma2[t][None]+np.einsum('san,kn->ksa',self.P,F,optimize=True)
            F=np.sum(self.pi[t][None]**2/mus[:,t]*D,axis=-1)
        initial_var=self.initial@(self.V[0]-self.v)**2
        return F@self.initial+initial_var

    def fitting_bound(self,Qhat,L):
        e2=(Qhat-self.Q)**2
        return sum(L**(t+1)*np.sum(self.target_dist[t,:,None]*self.pi[t]*e2[t]) for t in range(self.H))

    def oracle(self,myopic=False,floor=.25):
        F=np.zeros(self.S);mu=np.empty_like(self.pi)
        for t in range(self.H-1,-1,-1):
            continuation=np.einsum('san,n->sa',self.P,F)
            D=self.sigma2[t]+(0 if myopic else continuation)
            root=self.pi[t]*np.sqrt(np.maximum(D,0))
            low=np.zeros(self.S);high=np.ones(self.S)
            for _ in range(60):
                high=np.where(np.maximum(floor*self.pi[t],high[:,None]*root).sum(-1)<1,high*2,high)
            for _ in range(65):
                mid=(low+high)/2; total=np.maximum(floor*self.pi[t],mid[:,None]*root).sum(-1)
                low=np.where(total<1,mid,low);high=np.where(total>=1,mid,high)
            mt=np.maximum(floor*self.pi[t],high[:,None]*root)
            zero=root.sum(-1)<1e-14;mt[zero]=self.pi[t,zero]
            mt/=mt.sum(-1,keepdims=True);mu[t]=mt
            F=np.sum(self.pi[t]**2/mt*(self.sigma2[t]+continuation),axis=-1)
        return mu

def specified_model(H=6,inventory=4,vol_scale=1.,carryover=1.):
    nm=3;S=(inventory+1)*nm;K=18
    nxt=np.zeros((S,3,K),dtype=np.int16);base=np.zeros((S,3,K));term=np.zeros_like(base);p=np.zeros_like(base)
    transition=np.array([[.78,.17,.05],[.15,.65,.20],[.08,.25,.67]])
    spreads=np.array([.5,1.0,2.]);vol=np.array([.35,.9,2.0])*vol_scale
    for s in range(S):
      q=s//nm;z=s%nm
      for a in range(3):
       k=0
       for zz in range(3):
        for shock,ps in [(-1,.25),(0,.5),(1,.25)]:
         pf=np.clip(.6-.13*z-.13*shock,.1,.9) if a==0 and q else 0.
         for fill,pf0 in [(0,1-pf),(1,pf)]:
          x=min(q,fill if a==0 else a);qn=q-x
          price=shock*vol[zz]+carryover*.1*x*z
          cost=x*(-spreads[z]/2 if a==0 else spreads[z]/2+.05)+qn*price
          nxt[s,a,k]=qn*nm+zz
          base[s,a,k]=-cost/inventory if q else 0
          term[s,a,k]=-qn*(spreads[zz]/2+.05+.08*max(qn-1,0))/inventory
          p[s,a,k]=transition[z,zz]*ps*pf0;k+=1
    r=np.repeat(base[None],H,axis=0);r[-1]+=term
    initial=np.zeros(S);initial[inventory*nm:]=[.45,.35,.2]
    return Model('Specified',H,nm,inventory,initial,nxt,r,p,'fully specified finite model',1.,{'duration_seconds':1,'kernel_exact':True})

def calibrated_model(cal,H=6,inventory=4,draws=2048,duration=1.,seed=381,impact=1.,priority=1.):
    nxt,base,term,diag=qr_banks(np.array(cal['rates']),np.array(cal['marks']),np.array(cal['representatives']),
       np.array(cal['edges']),np.array(cal['reset_prob']),cal['queue_cap'],cal['spread_bps'],cal['move_bps'],
       inventory,duration,draws,seed,impact,priority)
    r=np.repeat(base[None],H,axis=0);r[-1]+=term
    initial=np.zeros((inventory+1)*9);initial[inventory*9:]=cal['initial_prob']
    prob=np.full(nxt.shape,1/draws)
    meta=dict(duration_seconds=duration,kernel_exact=False,kernel_draws_per_state_action=draws,
              construction_seed=seed,total_events=int(diag[0]),event_cap_hits=int(diag[1]),depth_cap_hits=int(diag[2]),
              impact_scale=impact,queue_priority=priority,calibration_date=cal['date'])
    return Model('QR_'+cal['asset'],H,9,inventory,initial,nxt,r,prob,'LOBSTER-calibrated projected queue-reactive',cal['spread_bps'],meta)

@njit
def sample_paths(initial,mu,nxt,reward,cdf,n,seed):
    np.random.seed(seed)
    H=mu.shape[0];states=np.zeros((n,H+1),np.int16);acts=np.zeros((n,H),np.int8);rews=np.zeros((n,H));beh=np.zeros((n,H))
    for i in range(n):
      states[i,0]=pick(initial)
      for t in range(H):
        s=states[i,t];a=pick(mu[t,s]);acts[i,t]=a;beh[i,t]=mu[t,s,a]
        u=np.random.random();lo=0;hi=cdf.shape[-1]-1
        while lo<hi:
            mid=(lo+hi)//2
            if cdf[s,a,mid]<u:lo=mid+1
            else:hi=mid
        k=lo;rews[i,t]=reward[t,s,a,k];states[i,t+1]=nxt[s,a,k]
    return states,acts,rews,beh

def sample(model,mu,n,seed):
    return sample_paths(model.initial,mu,model.nexts,model.reward,model.cdf,int(n),int(seed))

def fit_values(model,data,prior_strength=3.):
    states,actions,rewards,_=data;Q=np.zeros_like(model.Q);VH=np.zeros((model.H+1,model.S))
    for t in range(model.H-1,-1,-1):
        s=states[:,t];a=actions[:,t];y=rewards[:,t]+VH[t+1,states[:,t+1]]
        idx=s*3+a;counts=np.bincount(idx,minlength=model.S*3).reshape(model.S,3)
        sums=np.bincount(idx,weights=y,minlength=model.S*3).reshape(model.S,3)
        pooled=np.zeros((model.inventory+1,3))
        for q in range(model.inventory+1):
            mask=np.arange(model.S)//model.market_states==q
            den=counts[mask].sum(0);num=sums[mask].sum(0)
            pooled[q]=np.divide(num,den,out=np.zeros(3),where=den>0)
        prior=pooled[np.arange(model.S)//model.market_states]
        Q[t]=(sums+prior_strength*prior)/(counts+prior_strength)
        Q[t]=np.clip(Q[t],-model.CQ,model.CQ)
        VH[t]=np.sum(model.pi[t]*Q[t],axis=-1)
    return Q

def contributions(model,data,Qhat,mus,beta):
    """Return f=Omega*g, naive psi^2, and Omega. No truth is used here."""
    if mus.ndim==3:mus=mus[None]
    states,actions,rewards,_=data;N=len(states);K=len(mus)
    VH=np.zeros((model.H+1,model.S));VH[:-1]=np.sum(model.pi*Qhat,axis=-1)
    v=VH[0,states[:,0]];x=np.empty((model.H,N));rho=np.ones((K,N));omega=np.ones(N)
    g=np.broadcast_to(v*v,(K,N)).copy();psi=np.broadcast_to(v,(K,N)).copy()
    earlier=np.zeros((K,N))
    for t in range(model.H):
        s=states[:,t];a=actions[:,t]
        x[t]=rewards[:,t]+VH[t+1,states[:,t+1]]-Qhat[t,s,a]
        target=model.pi[t,s,a]
        omega*=np.divide(target,beta[t,s,a],out=np.zeros(N),where=beta[t,s,a]>0)
        rho*=np.divide(target[None],mus[:,t,s,a],out=np.zeros((K,N)),where=mus[:,t,s,a]>0)
        g+=2*v[None]*x[t][None]+rho*x[t][None]**2+2*earlier*x[t][None]
        earlier+=rho*x[t][None];psi+=rho*x[t][None]
    f=g*omega[None];f[:,omega==0]=0
    return f,psi*psi,omega

def dr_values(model,data,Qhat,mu):
    states,actions,rewards,_=data;VH=np.zeros((model.H+1,model.S));VH[:-1]=(model.pi*Qhat).sum(-1)
    psi=VH[0,states[:,0]].copy();rho=np.ones(len(states))
    for t in range(model.H):
        s=states[:,t];a=actions[:,t];rho*=model.pi[t,s,a]/mu[t,s,a]
        psi+=rho*(rewards[:,t]+VH[t+1,states[:,t+1]]-Qhat[t,s,a])
    return psi

"""Hanna fixed-fit DR-BPG equations, applied to the shared execution policy family."""

import numpy as np

from scipy.special import softmax

from numba import njit

def policy_and_score(model,theta):
    z=np.arange(model.S)%model.market_states
    imb=(z//3-z%3)/2 if model.market_states==9 else (z-1)*.5
    f=np.stack([np.broadcast_to(np.array([-1.,0.,1.]),(model.S,3)),
                imb[:,None]*np.array([-1.,0.,1.])],axis=-1)
    p=softmax(np.log(model.pi)+np.einsum('sad,d->sa',f,theta)[None],axis=-1)
    mu=.25*model.pi+.75*p
    score=.75*p[:,:,:,None]/mu[:,:,:,None]*(f[None]-np.sum(p[:,:,:,None]*f[None],axis=2)[:,:,None,:])
    zero=np.arange(model.S)//model.market_states==0
    mu[:,zero]=1/3;score[:,zero]=0
    return mu,score

def hanna_gradient(model,data,qh,mu,score):
    states,acts,r,_=data;n=len(states)
    vh=np.zeros((model.H+1,model.S));vh[:-1]=np.sum(model.pi*qh,axis=-1)
    psi=vh[0,states[:,0]].copy();rho=np.ones(n)
    prefix=np.zeros((n,2));deriv=np.zeros((n,2))
    for t in range(model.H):
        s=states[:,t];a=acts[:,t]
        prefix+=score[t,s,a]
        rho*=model.pi[t,s,a]/mu[t,s,a]
        dx=rho*(r[:,t]+vh[t+1,states[:,t+1]]-qh[t,s,a])
        psi+=dx;deriv-=dx[:,None]*prefix
    # d E_mu[psi_mu^2] = E_mu[psi^2 d log P_mu + 2 psi d psi].
    return psi,psi[:,None]**2*prefix+2*psi[:,None]*deriv

@njit
def fast_conditional_mse(pi,mu,Qhat,Vtrue,P,Rnext,Rmean,R2,initial,value):
    H,S,A=pi.shape;second=np.zeros(S)
    for t in range(H-1,-1,-1):
        new=np.zeros(S)
        for s in range(S):
            vh=0.
            for a in range(A):vh+=pi[t,s,a]*Qhat[t,s,a]
            new[s]=2*vh*Vtrue[t,s]-vh*vh
            for a in range(A):
                q=Qhat[t,s,a]
                z=R2[t,s,a]-2*q*Rmean[t,s,a]+q*q
                for k in range(S):
                    z+=P[s,a,k]*second[k]+2*Rnext[t,s,a,k]*Vtrue[t+1,k]-2*q*P[s,a,k]*Vtrue[t+1,k]
                new[s]+=pi[t,s,a]**2/mu[t,s,a]*z
        second=new
    return np.sum(initial*second)-value*value

def fast_C(model,mu,qh):
    return fast_conditional_mse(model.pi,mu,qh,model.V,model.P,model.Rnext,
                                model.Rmean,model.R2,model.initial,model.v)

"""Two-method calibrated comparison. Learners never access simulator truth.

Primary protocol: common continuous policy class, common independent pilot,
same total trajectory budget, native method-specific estimation rules.
"""

from pathlib import Path

import hashlib,json,time,platform

import numpy as np

import pandas as pd

from scipy.optimize import minimize

from scipy.stats import t as student_t

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')

class DesignObjective:
    """Algebraically exact S-hat and gradient, with theta-constant term separated.
    g=v^2+2v sum(x)+sum_t rho_t[x_t^2+2x_t sum_{u>t}x_u].
    Subtracting the constant improves optimizer conditioning, not its minimizer.
    """
    def __init__(self,model,data,qhat,beta):
        self.model=model;self.states,self.actions,rewards,_=data
        self.n=len(self.states);self.tt=np.arange(model.H)[:,None]
        self.ss=self.states[:,:-1].T;self.aa=self.actions.T
        vh=np.zeros((model.H+1,model.S));vh[:-1]=(model.pi*qhat).sum(-1)
        v=vh[0,self.states[:,0]]
        x=rewards.T+vh[self.tt+1,self.states[:,1:].T]-qhat[self.tt,self.ss,self.aa]
        target=model.pi[self.tt,self.ss,self.aa]
        self.target=target
        self.omega=np.prod(target/beta[self.tt,self.ss,self.aa],axis=0)
        later=np.cumsum(x[::-1],axis=0)[::-1]-x
        self.coeff=self.omega[None]*(x*x+2*x*later)
        self.constant=float(np.mean(self.omega*(v*v+2*v*x.sum(0))))
        # Deterministic sample-specific global Lipschitz bound, valid on [-1,1]^2.
        # Each log-mu derivative has norm <= 2 sqrt(2), and rho_t <= 4^(t+1).
        h=np.arange(1,model.H+1)
        self.lipschitz=float(np.sum(np.mean(np.abs(self.coeff),axis=1)*4.**h*h*2*np.sqrt(2)))

    def value_gradient(self,theta):
        mu,score=policy_and_score(self.model,np.asarray(theta))
        probs=mu[self.tt,self.ss,self.aa]
        rho=np.cumprod(self.target/probs,axis=0)
        prefix=np.cumsum(score[self.tt,self.ss,self.aa],axis=0)
        z=self.coeff*rho
        return float(z.sum()/self.n),-np.sum(z[...,None]*prefix,axis=(0,1))/self.n

    def full_value(self,theta):
        return self.constant+self.value_gradient(theta)[0]

def select_continuous(obj):
    # Same compact continuous class as Hanna. Grid is initialization/diagnosis,
    # not the candidate class. No population MSE or simulator Q is consulted.
    grid=np.array([(x,y) for x in np.linspace(-1,1,5) for y in np.linspace(-1,1,5)])
    vals=np.array([obj.value_gradient(x)[0] for x in grid])
    starts=[np.zeros(2),*grid[[0,4,20,24]],*grid[np.argsort(vals)[:3]]]
    candidates=[(vals.min(),grid[vals.argmin()],True)]
    nfev=0;failures=0
    for x in starts:
        res=minimize(obj.value_gradient,x,jac=True,method='L-BFGS-B',bounds=[(-1,1)]*2,
            options={'ftol':1e-12,'gtol':1e-8,'maxiter':150,'maxls':40})
        candidates.append((float(res.fun),res.x,bool(res.success)))
        nfev+=res.nfev;failures+=int(not res.success)
    value,theta,success=min(candidates,key=lambda x:x[0])
    radius=np.sqrt(2)/4
    # Since min_cont >= min_grid-L*r, this is a rigorous (usually loose)
    # upper bound on empirical optimization error, not a claim eta=0.
    eta_bound=max(0.,value-vals.min()+obj.lipschitz*radius)
    return theta,dict(empirical_S=value+obj.constant,grid_improvement=vals.min()-value,
        optimizer_success=success,failed_starts=failures,objective_evaluations=nfev,
        eta_certificate=eta_bound,projected_grad_norm=float(np.linalg.norm(
            theta-np.clip(theta-obj.value_gradient(theta)[1],-1,1))))

def enumerate_small(model,mu):
    rows=[([s],[],[],[],float(p)) for s,p in enumerate(model.initial) if p>0]
    for t in range(model.H):
        out=[]
        for st,ac,re,bp,p in rows:
            s=st[-1]
            for a in range(3):
                for j,pj in enumerate(model.prob[s,a]):
                    if pj>0:out.append((st+[int(model.nexts[s,a,j])],ac+[a],re+[model.reward[t,s,a,j]],bp+[mu[t,s,a]],p*mu[t,s,a]*pj))
        rows=out
    return tuple(np.array([r[j] for r in rows]) for j in range(4)),np.array([r[-1] for r in rows])

def numerical_checks():
    model=specified_model(H=2);theta=np.array([.23,-.31]);beta=.7*model.pi+.3/3
    qhat=fit_values(model,sample(model,beta,160,62118))
    data=sample(model,beta,640,21934);obj=DesignObjective(model,data,qhat,beta)
    mu,score=policy_and_score(model,theta);fd=[];step=1e-5
    for j in range(2):
        e=np.eye(2)[j]*step
        fd.append((obj.full_value(theta+e)-obj.full_value(theta-e))/(2*step))
    obs,prob=enumerate_small(model,mu);_,gr=hanna_gradient(model,obs,qhat,mu,score)
    exactgrad=prob@gr;truthfd=[]
    for j in range(2):
        e=np.eye(2)[j]*step
        truthfd.append((fast_C(model,policy_and_score(model,theta+e)[0],qhat)-fast_C(model,policy_and_score(model,theta-e)[0],qhat))/(2*step))
    des,pb=enumerate_small(model,beta)
    f=contributions(model,des,qhat,mu,beta)[0][0]
    selected,diag=select_continuous(obj)
    tests={
        'empirical objective equals original g formula':abs(obj.full_value(theta)-contributions(model,data,qhat,mu,beta)[0].mean()),
        'empirical analytic gradient finite difference':np.max(np.abs(obj.value_gradient(theta)[1]-fd)),
        'Hanna gradient exact expectation finite difference':np.max(np.abs(exactgrad-truthfd)),
        'reference second moment identity':abs(pb@f-(fast_C(model,mu,qhat)+model.v**2)),
        'native fast variance equals independent recursion':abs(fast_C(model,mu,qhat)-model.moments(mu,qhat)[1][0]),
        'common policy family identical':np.max(np.abs(mu-model.candidates(np.array([theta]))[1][0])),
        'optimizer at least as good as initialization grid':max(0.,-diag['grid_improvement'])}
    frame=pd.DataFrame([dict(check=k,absolute_error=float(v),passed=bool(v<1e-7)) for k,v in tests.items()])
    assert frame.passed.all(),frame
    return frame
