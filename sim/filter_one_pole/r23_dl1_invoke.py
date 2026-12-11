"""Record Python file accesses, imported modules, exceptions, and wall time."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import sys,os,json,time,traceback,runpy
from pathlib import Path
start=time.monotonic();accesses=set()
out=Path(os.environ['R23_OUT']);out.mkdir(exist_ok=True)
def audit(event,args):
    if event=='open' and isinstance(args[0],str):accesses.add((args[0],str(args[1]),str(args[2])))
sys.addaudithook(audit)
rc=0;failure=None
try:runpy.run_path(str(Path(__file__).with_name('r23_dl1.py')),run_name='__main__')
except BaseException as exc:
    rc=1;failure=traceback.format_exc();traceback.print_exc()
finally:
    modules=sorted({getattr(m,'__file__','') for m in sys.modules.values() if isinstance(getattr(m,'__file__',None),str)})
    record=dict(python_file_accesses=[dict(path=p,mode=m,flags=f) for p,m,f in sorted(accesses)],imported_files=modules,wall_s=time.monotonic()-start,exception_verbatim=failure,exit_code=rc,conclusion='')
    (out/'invocation.json').write_text(json.dumps(record,indent=2)+'\n')
sys.exit(rc)
