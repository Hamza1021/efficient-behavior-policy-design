"""Recompute calibration from the included raw files, without a download."""
from pathlib import Path
import json, sys, time
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'market_execution_runtime'
sys.path.insert(0,str(R))
from calibrate import calibrate_pair
start=time.time(); original=json.loads((R/'calibration.json').read_text())['calibration']
keys=['message_sha256','book_sha256','rates','marks','edges','representatives',
      'reset_prob','initial_prob','spread_bps','move_bps','unit_shares','queue_cap']
checks=[]
for ticker, old in original.items():
    message=next((R/'raw'/ticker).glob('*_message_5.csv'))
    book=message.with_name(message.name.replace('_message_','_orderbook_'))
    fitted,_=calibrate_pair(message,book,ticker)
    for key in keys:checks.append({'stock':ticker,'field':key,'matches':fitted[key]==old[key]})
    print(ticker, 'PASS' if all(x['matches'] for x in checks if x['stock']==ticker) else 'FAIL', flush=True)
report={'all_passed':all(x['matches'] for x in checks),'checks':checks,'elapsed_seconds':time.time()-start}
out=ROOT/'review_validation';out.mkdir(exist_ok=True)
(out/'calibration_check.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['all_passed'], 'Recomputed calibration differs from the study.'
