'Simulation input or numerical reduction.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import argparse
import contextlib
import json
from pathlib import Path
import runpy
import sys
import meep as mp
import numpy as np


class Tee:
    def __init__(self, file): self.file=file
    def write(self, text):
        sys.__stdout__.write(text); self.file.write(text); self.file.flush()
    def flush(self): sys.__stdout__.flush(); self.file.flush()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--tutorial',type=Path,required=True); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    versions={'meep_version':mp.__version__,'numpy_version':np.__version__}
    print(versions,flush=True)
    with (a.out/'tutorial.log').open('w') as f, contextlib.redirect_stdout(Tee(f)):
        print(versions)
        result=runpy.run_path(str(a.tutorial),run_name='__main__')
    fd=float(np.asarray(result['fnd_directional_deriv']).squeeze())
    adj=float(np.asarray(result['adj_directional_deriv']).squeeze())
    rel=float(abs(fd-adj)/abs(fd))
    rec=dict(versions,documented_fd=-0.00284452,documented_adjoint=-0.00252470,
             documented_relative_error=0.112432,reproduced_fd=fd,reproduced_adjoint=adj,
             reproduced_relative_error=rel,fd_relative_to_documented=abs(fd/(-0.00284452)-1),
             adjoint_relative_to_documented=abs(adj/(-0.00252470)-1),
             passed=bool(abs(fd/(-0.00284452)-1)<=.02 and abs(adj/(-0.00252470)-1)<=.02),
             source_url='https://meep.readthedocs.io/en/latest/Python_Tutorials/Adjoint_Solver/',
             log_path=str(a.out/'tutorial.log'))
    (a.out/'tutorial.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec),flush=True)
    if not rec['passed']: raise RuntimeError('official tutorial agreement not reproduced')


if __name__=='__main__': main()
