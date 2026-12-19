from engine import *
import legacy_core

def forward_second(model,mu,qh):
    vh=np.zeros_like(model.V);vh[:-1]=(model.pi*qh).sum(-1)
    total=model.initial@(2*vh[0]*model.V[0]-vh[0]**2);weights=model.initial.copy()
    for t in range(model.H):
        x=model.reward[t]+vh[t+1,model.nexts]-qh[t,:,:,None]
        d=model.V[t+1,model.nexts]-vh[t+1,model.nexts]
        local=np.sum(model.prob*(x*x+2*x*d),axis=-1)
        coeff=model.pi[t]**2/mu[t];total+=np.sum(weights[:,None]*coeff*local)
        weights=np.einsum('s,sa,san->n',weights,coeff,model.P)
    return total

def validate():
    rows=legacy_core.numerical_checks().to_dict('records')
    for model in load_models():
        p,mus=model.candidates();beta=.7*model.pi+.3/3
        data=sample(model,beta,160,314);qh=fit_values(model,data)
        for k in (0,12,24):
            C=fast_C(model,mus[k],qh)
            tests={f'{model.name} k{k} forward reference identity':abs(forward_second(model,mus[k],qh)-(C+model.v**2)),
              f'{model.name} k{k} unbiased fitted':abs(mean_dr(model.pi,mus[k],qh,model.P,model.Rmean,model.initial)-model.v),
              f'{model.name} k{k} independent variance':abs(C-model.moments(mus[k],qh)[1][0]),
              f'{model.name} k{k} exact decomposition':abs(C-risks(model,mus[k],model.Q)[0]-penalty_many(model.pi,mus[k:k+1],qh-model.Q,model.P,model.initial)[0])}
            for name,err in tests.items():rows.append(dict(check=name,absolute_error=err,relative_error=err/(1+abs(C)),passed=err<1e-8*(1+abs(C))))
        o=FastObjective(model,data,qh,beta);old=DesignObjective(model,data,qh,beta);th=np.array([.23,-.31]);step=1e-5
        grad=np.array([(o.full_value(th+np.eye(2)[j]*step)-o.full_value(th-np.eye(2)[j]*step))/(2*step) for j in range(2)])
        vals={'fast objective equals original':abs(o.full_value(th)-old.full_value(th)),
          'fast objective gradient':np.max(abs(grad-o.value_gradient(th)[1])),
          'short tail criterion':np.max(abs(contributions(model,data,qh,mus,beta)[0]-legacy_core.contributions(model,data,qh,mus,beta)[0]))}
        for name,err in vals.items():rows.append(dict(check=model.name+' '+name,absolute_error=err,passed=err<1e-7))
    d=save_table('numerical_checks',rows);assert d.passed.all(),d[~d.passed];return d
if __name__=='__main__':print(validate().to_string(index=False))
