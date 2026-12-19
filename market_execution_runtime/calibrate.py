"""LOBSTER calibration for a finite, projected queue-reactive execution model.
Calibration data are NOT the pilot/design/final samples of the learning experiment.
"""
from pathlib import Path
import json, hashlib, zipfile, urllib.request
import numpy as np
import pandas as pd

TICKERS = ('AAPL', 'AMZN', 'MSFT')
EVENT_NAMES = ('bid_add','bid_cancel','bid_trade','ask_add','ask_cancel','ask_trade',
               'external_up','external_down')

def obtain_public_samples(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        folder = root/ticker
        if list(folder.glob('*message_5.csv')): continue
        url = f'https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_{ticker}_2012-06-21_5.zip'
        archive = root/(ticker+'.zip')
        if not archive.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                archive.write_bytes(response.read())
        with zipfile.ZipFile(archive) as z:
            folder.mkdir(exist_ok=True)
            for member in z.namelist():
                if Path(member).name != member: raise ValueError('Unexpected archive path')
                z.extract(member, folder)

def queue_state(qb, qa, edges):
    return np.searchsorted(edges[0], qb, side='right')*3 + np.searchsorted(edges[1], qa, side='right')

def calibrate_pair(message_path, book_path, ticker, split_fraction=.70):
    message_path, book_path = Path(message_path), Path(book_path)
    msg = pd.read_csv(message_path, header=None).to_numpy()
    book = pd.read_csv(book_path, header=None, usecols=range(4)).to_numpy()
    if len(msg) != len(book): raise ValueError('Message/book row counts differ')
    pre, post, ev = book[:-1], book[1:], msg[1:]
    times = msg[:,0].astype(float)
    dt = np.diff(times)
    valid = (dt>=0)&(pre[:,0]>pre[:,2])&(pre[:,1]>0)&(pre[:,3]>0)&(ev[:,1]!=7)
    cutoff = times[0] + split_fraction*(times[-1]-times[0])
    train = valid & (ev[:,0] <= cutoff)
    test = valid & (msg[:-1,0] >= cutoff)
    # Thresholds and quantization unit use training data only.
    shares_unit = max(1., float(np.median(ev[train & (ev[:,1]==4),3])))
    edges = np.array([np.quantile(pre[train,3],[1/3,2/3]),
                      np.quantile(pre[train,1],[1/3,2/3])])/shares_unit
    # Keep bins distinct even for a stock dominated by one quoted size.
    for row in edges:
        if row[1] <= row[0]: row[1] = row[0]+1.
    qb, qa = pre[:,3]/shares_unit, pre[:,1]/shares_unit
    state = queue_state(qb,qa,edges)
    poststate = queue_state(post[:,3]/shares_unit,post[:,1]/shares_unit,edges)
    kind = np.full(len(ev),-1,dtype=int)
    for side, base, price_col in [(1,0,2),(-1,3,0)]:
        at_best = (ev[:,5]==side)&(ev[:,4]==pre[:,price_col])
        for types, offset in [([1],0),([2,3],1),([4],2)]:
            kind[at_best & np.isin(ev[:,1],types)] = base+offset
    # Price moves not caused by modeled top-queue removal get their own rates.
    dmid = ((post[:,0]+post[:,2])-(pre[:,0]+pre[:,2]))/2
    removal = np.isin(kind,[1,2,4,5])
    kind[(dmid>0)&~removal] = 6
    kind[(dmid<0)&~removal] = 7
    exposure = np.bincount(state[train], weights=dt[train], minlength=9)
    counts = np.zeros((9,8))
    for e in range(8): counts[:,e] = np.bincount(state[train & (kind==e)],minlength=9)
    global_rates = counts.sum(0)/exposure.sum()
    prior_seconds = 2.0
    rates = (counts+prior_seconds*global_rates)/(exposure[:,None]+prior_seconds)
    reps = []
    for st in range(9):
        mask=train&(state==st)
        reps.append([max(1,round(float(np.median(qb[mask])))) if mask.any() else st//3*3+1,
                     max(1,round(float(np.median(qa[mask])))) if mask.any() else st%3*3+1])
    cap = max(10,int(np.ceil(np.quantile(np.r_[qb[train],qa[train]],.995))))
    reps = np.clip(reps,1,cap).astype(int)
    marks=[]
    for e in range(6):
        sizes=ev[train&(kind==e),3]/shares_unit
        if not len(sizes): sizes=np.ones(1)
        marks.append(np.clip(np.rint(np.quantile(sizes,np.linspace(.005,.995,100))),1,cap).astype(int).tolist())
    reset=[]
    for sign in [1,-1]:
        mask=train&(dmid*sign>0)
        probs=np.bincount(poststate[mask],minlength=9).astype(float)+.1
        reset.append((probs/probs.sum()).tolist())
    mid=(pre[:,0]+pre[:,2])/2/10000
    tick_bps=float(10000*.01/np.median(mid[train]))
    spread_bps=float(np.median((pre[train,0]-pre[train,2])/10000/mid[train]*10000))
    move_abs=np.abs(dmid[train & (dmid!=0)])/100 # half-price move in 1-cent ticks
    move_ticks=float(np.median(move_abs)) if len(move_abs) else .5
    move_ticks=max(.5,move_ticks)
    diagnostics=[]
    for split, mask in [('train',train),('heldout_time',test)]:
        expo=np.bincount(state[mask],weights=dt[mask],minlength=9)
        for e in range(8):
            c=np.bincount(state[mask&(kind==e)],minlength=9)
            for st in range(9):
                diagnostics.append(dict(asset=ticker,split=split,state=st,event=EVENT_NAMES[e],
                    seconds=expo[st],count=int(c[st]),observed_rate=c[st]/expo[st] if expo[st]>0 else np.nan,
                    fitted_rate=rates[st,e]))
    modeled=train&(kind>=0)
    test_exposure=np.bincount(state[test],weights=dt[test],minlength=9)
    starts=np.arange(cutoff+5,times[-1]-5,5.)
    ii=np.searchsorted(times,starts,side='right')-1
    jj=np.searchsorted(times,starts+5.,side='right')-1
    mid_all=(book[:,0]+book[:,2])/2
    increments=(mid_all[jj]-mid_all[ii])/mid_all[ii]*10000
    cal=dict(asset=ticker,date=message_path.name.split('_')[1],
        source_url=f'https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_{ticker}_2012-06-21_5.zip',
        message_sha256=hashlib.sha256(message_path.read_bytes()).hexdigest(),
        book_sha256=hashlib.sha256(book_path.read_bytes()).hexdigest(),
        rows=len(msg),first_second=float(times[0]),last_second=float(times[-1]),split_second=float(cutoff),
        train_seconds=float(exposure.sum()),heldout_seconds=float(dt[test].sum()),
        train_events=int(modeled.sum()),heldout_events=int((test&(kind>=0)).sum()),
        unit_shares=shares_unit,edges=edges.tolist(),representatives=reps.tolist(),queue_cap=cap,
        rates=rates.tolist(),marks=marks,reset_prob=reset,
        initial_prob=(exposure/exposure.sum()).tolist(),
        heldout_initial_prob=(test_exposure/test_exposure.sum()).tolist(),
        heldout_5sec_price_mean=float(increments.mean()),heldout_5sec_price_variance=float(increments.var()),
        heldout_price_windows=len(increments),spread_bps=spread_bps,
        tick_bps=tick_bps,move_bps=move_ticks*tick_bps,
        prior_seconds=prior_seconds,hidden_events_excluded=int((train&(ev[:,1]==5)).sum()))
    return cal,diagnostics

def calibrate_all(root):
    root=Path(root); calibrations={}; diagnostics=[]
    # Put licensed standard LOBSTER message/book CSV pairs in subdirectories here.
    for mp in sorted(root.rglob('*_message_*.csv')):
        bp=mp.with_name(mp.name.replace('_message_','_orderbook_'))
        if not bp.exists(): continue
        ticker=mp.name.split('_')[0]
        key=ticker if ticker not in calibrations else ticker+'_'+mp.name.split('_')[1]
        cal,diag=calibrate_pair(mp,bp,key)
        calibrations[key]=cal; diagnostics.extend(diag)
    return calibrations,pd.DataFrame(diagnostics)