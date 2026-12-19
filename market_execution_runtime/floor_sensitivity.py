from engine import *
rows=[]
for model in load_models():
 nu=.5*model.pi+.5/3;beta=.7*model.pi+.3/3
 for rep in range(400):
  qh=fit_values(model,sample(model,nu,320,seed_for(MASTER,'floorpilot',model.name,rep)))
  des=sample(model,beta,640,seed_for(MASTER,'floordesign',model.name,rep))
  for floor in [.25,.5,.75]:
   _,mus=model.candidates(floor=floor);C=risks(model,mus,qh);f=contributions(model,des,qh,mus,beta)[0];sh=f.mean(1);k=int(sh.argmin())
   rows.append(dict(model=model.name,rep=rep,floor=floor,C_selected=C[k],C_on=C[12],C_min=C.min(),C_max=C.max(),
      delta=np.max(abs(sh-(C+model.v**2))),regret=C[k]-C.min(),selected_high_risk=C[k]>10*C[12],selected=k))
 print(model.name,'done',flush=True)
d=save_table('floor_sensitivity_raw',rows);print(save_table('floor_sensitivity',grouped(d,['model','floor'],['C_selected','C_on','C_min','C_max','delta','regret','selected_high_risk'])).to_string(index=False))
