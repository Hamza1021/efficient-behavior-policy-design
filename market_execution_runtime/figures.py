from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;OUT=ROOT/'results';FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':140})
COL={'Specified':'#243F66','AAPL':'#00817A','AMZN':'#C17B13','MSFT':'#9D4776'}
def save(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
def make_figures():
 d=pd.read_csv(OUT/'part1_budget_gains.csv');fig,ax=plt.subplots(figsize=(7,3.1))
 for name,g in d.groupby('model',sort=False):
  ax.plot(g.m,g.gain_total6000,'o-',label=name,color=COL[name]);ax.fill_between(g.m,g.lo,g.hi,color=COL[name],alpha=.12)
 ax.axhline(0,color='#888',lw=1);ax.set(xlabel='Pilot trajectories m',ylabel='MSE reduction versus sample mean (%)',xticks=[80,320,1280]);ax.legend(ncol=4,frameon=False,loc='lower left');ax.grid(alpha=.15);save(fig,'pilot_budget')
 d=pd.read_csv(OUT/'part2_risk.csv');fig,axes=plt.subplots(1,2,figsize=(7,2.8))
 for name,g in d.groupby('model',sort=False):
  axes[0].plot(g.m,g.penalty_on,'o-',color=COL[name],label=name)
  axes[1].plot(g.m,g.max_penalty,'o-',color=COL[name],label=name)
 for ax in axes:ax.set(xlabel='Pilot trajectories m',yscale='log',xticks=[80,320,1280]);ax.grid(alpha=.15)
 axes[0].set(title='Penalty at on-policy design',ylabel='Prediction-error penalty (bps²)')
 axes[1].set(title='Maximum over all 25 candidates');axes[0].legend(frameon=False,fontsize=8);save(fig,'pilot_penalty')
 d=pd.read_csv(OUT/'part3_summary.csv');d=d[d.m==320];fig,axes=plt.subplots(1,2,figsize=(7,2.8))
 for name,g in d.groupby('model',sort=False):
  axes[0].plot(g.B,g.delta,'o-',color=COL[name],label=name);axes[1].plot(g.B,g.regret,'o-',color=COL[name],label=name)
 for ax in axes:ax.set(xlabel='Design trajectories B',yscale='log',xticks=[160,640,2560]);ax.grid(alpha=.15)
 axes[0].set(title='Largest criterion error',ylabel='bps²');axes[1].set(title='Conditional selection regret');axes[0].legend(frameon=False,fontsize=8);save(fig,'design_errors')
 d=pd.read_csv(OUT/'part3_final.csv');fig,axes=plt.subplots(2,2,figsize=(7,4))
 for ax,(name,g) in zip(axes.flat,d.groupby('model',sort=False)):
  ax.plot(g.n,g.integrated_mse,'o-',color=COL[name],label='Integrated MSE');ax.plot(g.n,g.raw_mse,'s--',color='#777',label='Raw MSE')
  ax.set(title=name,xlabel='Final trajectories n',yscale='log');ax.grid(alpha=.15)
 axes[0,0].legend(fontsize=8,frameon=False);fig.tight_layout();save(fig,'raw_integrated')
if __name__=='__main__':make_figures()
