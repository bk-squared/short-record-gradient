'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse,csv,json
from pathlib import Path
import numpy as np
import xm_meep as base
from xm_round4 import run
from round5_common import csvwrite
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--law',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
assert base.VERSIONS==dict(meep_version='1.34.0',numpy_version='1.26.4');base.source_audit(a.out)
rows=list(csv.DictReader((a.law/'law.csv').open()));result=[];references=[]
for q in (300,1000):
 rr=[x for x in rows if int(x['q_d'])==q];assert len(rr)==9;f=float(rr[0]['frequency_hz'])*base.UNIT/base.C0
 ref,_=run(q,2,f,.5,gradient=True);references.append(dict(q_d=q,reference=ref,**base.VERSIONS));base.write(a.out/'references.json',dict(boards=references))
 for x in rr:
  T=float(x['T_s'])*base.C0/base.UNIT;r,_=run(q,2,f,.5,gradient=True,T=T)
  result.append(dict(q_d=q,tau_multiple=float(x['tau_multiple']),T_s=float(x['T_s']),frequency_hz=float(x['frequency_hz']),adjoint_J=r['adjoint'],adjoint_end_meep=r['adjoint_end'],adjoint_cap_compliant=bool(abs(r['adjoint_end']-T)<=.250001),forward_end_meep=r['forward_end'],adjoint_source_end_meep=r['adjoint_source_end'],J=r['J'],reference_adjoint_J=ref['adjoint'],**base.VERSIONS,verdict='not judged'))
  csvwrite(a.out/'adjoints.csv',result);print('unjudged adjoint',result[-1],flush=True)
base.write(a.out/'method.json',dict(law_source=str(a.law),unjudged=True,historical_traces_unchanged=True))
