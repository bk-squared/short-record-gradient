"""Compute requested r and epsilon independently from saved complex spectra."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
from _paths import inputs as _public_inputs
_public_input = _public_inputs(['r24c-report-record-1'])
from pathlib import Path
import csv,json,shutil,hashlib,os,sys
import numpy as np

BASE=Path(__file__).resolve().parent
OUT=BASE/'round24c_results'
SUB=json.loads((OUT/'submission.json').read_text())
ROOT=Path(SUB['root']);DATA=ROOT/'results'
SOURCE=ROOT.parent/_public_input('r24c-report-record-1')
ITS=[0,7,11,13,40]

def dump(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def ranks(x):
    order=np.argsort(x,kind='stable');ans=np.empty(len(x),float);lo=0
    while lo<len(x):
        hi=lo+1
        while hi<len(x) and x[order[hi]]==x[order[lo]]:hi+=1
        ans[order[lo:hi]]=(lo+hi-1)/2+1;lo=hi
    return ans

def main():
    complete=json.loads((DATA/'completion.json').read_text())
    acquisition=json.loads((DATA/'acquisition.json').read_text())
    frozen=json.loads((SOURCE/'frozen.json').read_text());rows=[];chain=[];extracts=[];peaks=[];modes=[]
    stored=list(csv.DictReader((SOURCE/'A_gradient_comparisons.csv').open()))
    short=np.load(SOURCE/'arm_A.npz')['gradients']
    for i in ITS:
        with np.load(DATA/f'A_{i:03d}_spectra.npz') as z:
            f=z['bins_hz'];t=z['t_T'];ref=z['t_ref'];S=z['S_ref'];dt=float(z['dt']);alpha=float(z['alpha_per_s']);f110=float(z['f110_hz']);pk=float(z['peak_abs_S']);pf=float(z['peak_f_hz'])
            assert int(z['T_steps'])==273555 and int(z['ref_steps'])==2250752
            T=273555*dt;dw=2*np.pi*(f-f110)
            r=np.abs(t-ref)/np.abs(ref)
            eps=np.exp(-alpha*T)*np.abs(1+(alpha+1j*dw)*T)
            rel=20*np.log10(np.abs(S)/pk)
            for b in range(3):
                rows.append(dict(design_i=i,bin_b=b,f_bin_hz=float(f[b]),f110_hz=f110,alpha_per_s=alpha,alpha_T=alpha*T,dw_over_linewidth=float(dw[b]/(2*alpha)),S21_ref_abs=float(abs(S[b])),S21_ref_peak_relative_db=float(rel[b]),r=float(r[b]),eps=float(eps[b]),r_over_eps=float(r[b]/eps[b]),within_20db=bool(rel[b]>=-20),ratio_in_declared_interval=bool(.8<=r[b]/eps[b]<=1.25),stored_objective_gradient_error=float(stored[i]['relative_gradient_error'])))
            peaks.append(dict(design_i=i,peak_f_hz=pf,peak_abs_S=pk,window_lower_hz=f110-20*frozen['HWHM_start_hz'],window_upper_hz=f110+20*frozen['HWHM_start_hz']))
        with np.load(SOURCE/f'A_{i:03d}_truth.npz') as z:
            g=z['g'].astype(float);error=np.linalg.norm(short[i].astype(float)-g)/np.linalg.norm(g)
        chain.append(dict(design_i=i,stored_objective_gradient_error=float(stored[i]['relative_gradient_error']),recomputed_from_stored_gradients=float(error),truth_gradient_norm=float(np.linalg.norm(g)),parameterization='16 direct epsilon_r parameters as stored by attempt 1'))
        extraction=json.loads((DATA/f'A_{i:03d}_extraction.json').read_text());extracts.append(dict(design_i=i,**extraction))
        mode=json.loads((DATA/f'A_{i:03d}_mode.json').read_text());modes.append(dict(design_i=i,solve_s=mode['solve_s'],f110_hz=mode['mode']['f_hz'],alpha_per_s=mode['mode']['alpha_per_s'],f110_minus_stored_hz=mode['mode']['f_hz']-mode['stored_mode']['f_hz'],alpha_minus_stored_per_s=mode['mode']['alpha_per_s']-mode['stored_mode']['alpha_per_s']))
    rho=float(np.corrcoef(ranks(np.array([r['r'] for r in rows])),ranks(np.array([r['eps'] for r in rows])))[0,1])
    dominated=[r for r in rows if r['within_20db']]
    summary=dict(spearman_rho=rho,n_pairs=len(rows),within_20db_pairs=len(dominated),within_20db_and_ratio_outside_interval=sum(not r['ratio_in_declared_interval'] for r in dominated),T_s=273555*acquisition['scene']['dt_s'],reference_T_s=2250752*acquisition['scene']['dt_s'],start_linewidth_hz=2*frozen['HWHM_start_hz'])
    csvout('per_bin.csv',rows);csvout('objective_gradient_errors.csv',chain);csvout('peaks.csv',peaks);csvout('identification_comparison.csv',modes);dump('summary.json',summary);dump('extraction_checks.json',extracts)
    for f in DATA.glob('*.json'):shutil.copy2(f,OUT/f.name)
    os.environ["MPLCONFIGDIR"]=str(OUT/"mplconfig")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False}):
        fig,ax=plt.subplots(figsize=(7.4,4.6),layout='constrained')
        colors=plt.get_cmap('tab10')
        for k,i in enumerate(ITS):
            rr=[r for r in rows if r['design_i']==i];x=[r['dw_over_linewidth'] for r in rr]
            ax.semilogy(x,[r['r'] for r in rr],'o-',color=colors(k),label=f'i = {i}: measured r',markersize=5)
            ax.semilogy(x,[r['eps'] for r in rr],'x--',color=colors(k),markersize=6)
        from matplotlib.lines import Line2D
        handles,labels=ax.get_legend_handles_labels();handles.append(Line2D([0],[0],color='0.25',marker='x',linestyle='--'));labels.append('epsilon (same design color)')
        ax.legend(handles,labels,fontsize=8,ncol=2);ax.set_xlabel(r'Signed detuning $\Delta\omega/(2\alpha)$ (design FWHM)');ax.set_ylabel('Relative sensitivity error');ax.grid(True,which='major',alpha=.2)
        fig.savefig(OUT/'detuning_sensitivity.png',dpi=200);fig.savefig(OUT/'detuning_sensitivity.pdf');plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
