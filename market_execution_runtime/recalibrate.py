from calibrate import *
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).parent;raw=root/'raw';raw.mkdir(exist_ok=True)
def get(ticker):
    archive=root/(ticker+'_sample.zip')
    if not archive.exists():
        with urllib.request.urlopen(f'https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_{ticker}_2012-06-21_5.zip',timeout=40) as r:archive.write_bytes(r.read())
    dest=raw/ticker;dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if Path(member).name!=member:raise ValueError('Unexpected archive member')
            z.extract(member,dest)
    return ticker
with ThreadPoolExecutor(3) as pool:print(list(pool.map(get,TICKERS)))
old=json.loads((root/'calibration.json').read_text())['calibration'];cals={};diags=[];checks=[]
for mp in sorted(raw.rglob('*_message_5.csv')):
    ticker=mp.name.split('_')[0];c,d=calibrate_pair(mp,mp.with_name(mp.name.replace('message','orderbook')),ticker)
    cals[ticker]=c;diags+=d
    for key in ['message_sha256','book_sha256','rates','marks','edges','representatives','reset_prob','initial_prob','spread_bps','move_bps','unit_shares','queue_cap']:
        match=c[key]==old[ticker][key];checks.append(dict(asset=ticker,field=key,match=match))
print(pd.DataFrame(checks).groupby('asset').match.all())
assert all(x['match'] for x in checks),'Calibration changed; rerun all models required'
(root/'results'/'recalibration_checks.csv').write_text(pd.DataFrame(checks).to_csv(index=False))
(root/'results'/'calibration_diagnostics.csv').write_text(pd.DataFrame(diags).to_csv(index=False))
(root/'calibration_verified.json').write_text(json.dumps(cals,indent=2))
