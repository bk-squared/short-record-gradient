"""Copy completed outputs, verifying every copy; run again after job terminates."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from pathlib import Path
import hashlib,json,shutil,csv,math
P=Path(__file__).resolve().parent
R=Path(json.loads((P/'run_location.json').read_text())['record_root'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
manifest={}
for done in sorted((R/'results').glob('design_*.json')):
 k=json.loads(done.read_text())['row']['k']
 for n in [done.name,f'raw_{k:02d}.npy',f'derived_{k:02d}.npz']:
  src=R/'results'/n; dst=P/n
  # Completed immutable records may already be present from a previous collection.
  if not dst.exists():shutil.copyfile(src,dst)
  a=sha(src);b=sha(dst);assert a==b,n
  manifest[n]=a
for n in ['scan.csv','run_meta.json','smoke.json','smoke.npz','compiles.json','formula_test.json']:
 src=R/'results'/n
 if src.exists():
  shutil.copyfile(src,P/n);a=sha(src);assert a==sha(P/n),n;manifest[n]=a
(P/'copied_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
if (P/'scan.csv').exists():
 rows=list(csv.DictReader((P/'scan.csv').open()))
 for k,row in enumerate(rows):
  assert int(row['k'])==k
  assert math.isclose(float(row['c_k']),-4+k/3,abs_tol=1e-14)
  assert math.isclose(float(row['d_k']),-(-4+k/3)*.00385,abs_tol=1e-14)
  assert len(row)==57 and all(math.isfinite(float(v)) for v in row.values())
 print('Copied and hash-compared',len(rows),'design rows;',len(manifest),'files',flush=True)
