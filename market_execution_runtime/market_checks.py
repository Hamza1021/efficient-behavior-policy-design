from engine import *
rows=[]
cal=json.loads((ROOT/'calibration.json').read_text())['calibration']
for key,c in sorted(cal.items()):
 nxt,r,_,diag=qr_banks(np.array(c['rates']),np.array(c['marks']),np.array(c['representatives']),
   np.array(c['edges']),np.array(c['reset_prob']),c['queue_cap'],c['spread_bps'],c['move_bps'],1,5.,8192,seed_for(MASTER,'market',key),1.,1.,True)
 initial=np.array(c['heldout_initial_prob']);moves=-r[9:,0];mean=float(initial@moves.mean(1));var=float(initial@(moves*moves).mean(1)-mean**2)
 end=np.zeros(9)
 for z in range(9):end+=initial[z]*np.bincount(nxt[9+z,0]%9,minlength=9)/nxt.shape[-1]
 rows.append(dict(model=key,observed_variance=c['heldout_5sec_price_variance'],simulated_variance=var,variance_ratio=var/c['heldout_5sec_price_variance'],queue_TV=.5*abs(end-initial).sum(),event_cap_hits=int(diag[1])))
print(save_table('market_validation',rows).to_string(index=False))
rows=[]
for kernel in [0,1,2]:
 for m in load_models(kernel=kernel):
  dp=dp_allocation(m.pi,m.P,m.sigma2);my=dp_allocation(m.pi,m.P,m.sigma2,myopic=True)
  v=risks(m,np.stack([m.pi,dp,my]),m.Q)
  rows.append(dict(model=m.name,kernel=kernel,on=v[0],dp=v[1],myopic=v[2],gain_on=100*(1-v[1]/v[0]),gain_myopic=100*(1-v[1]/v[2])))
print(save_table('kernel_sensitivity',rows).to_string(index=False))
