"""Round 21 shared research helpers; no product-source changes."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import contextlib
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import rfx  # Pin package before legacy research helpers adjust sys.path.

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE/'r21_support'))


def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,complex): return dict(re=v.real,im=v.imag)
    if isinstance(v,float) and not math.isfinite(v): return None
    return v


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(v),indent=2,allow_nan=False,ensure_ascii=False)+'\n')


def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(clean(rows))

