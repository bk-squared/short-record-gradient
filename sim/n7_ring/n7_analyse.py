'Numerical simulation or post-processing.'

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


EMPTY_NOTE = ''
FORMULAS = dict(
    epsilon_S="abs(E_T(f)-E_full(f))/abs(E_full(f)); nominal left-sum DFT from t=0",
    N_1pct="6.64/(alpha*round_trip_time)", N_S_1pct="4.61/(alpha*round_trip_time)",
    epsilon_g="abs(g_T(f)-g_full(f))/abs(g_full(f))",
    g="dt*sum_n((Ez_plus[n]-Ez_minus[n])/(2*h))*exp(-2j*pi*f*t[n])",
    estimate="(1+alpha*T)*exp(-alpha*T)",
    alpha="-Re(s)=pi*f/Q", Q="pi*f/alpha",
    F_D="exp(alpha*t_p)*(1+alpha*T-alpha*t_p)/(1+alpha*T)",
    round_trip="1/(f[k+1]-f[k]); mode interior uses centred adjacent FSR",
    kappa="1/(1+alpha*dln(r_at_tp)/dp/(ds/dp))",
    residue="r_at_tp=c*exp(s*(t_p-t_window_start))",
    neighbour_gradient="d/dp[r_at_tp*exp(-s*t_p)*dt/(1-exp((s-2j*pi*f)*dt))]",
)


def clean(x):
    """Convert nested NumPy measurements and complex values to JSON-compatible values."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, complex):
        return dict(real=x.real, imag=x.imag)
    return x


def write(path, data):
    """Write finite measurements, explicitly encoding complex quantities."""
    path.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sensitivity_curve(t, plus, minus, h, frequency, stops):
    """Compare each prefix's native left-sum complex DFT derivative to the full one."""
    dt = float(t[1] - t[0])
    derivative = (np.asarray(plus) - np.asarray(minus)) / (2 * h)
    accumulated = np.cumsum(dt * derivative * np.exp(-2j * np.pi * frequency * t))
    full = accumulated[-1]
    if not np.isfinite(full) or abs(full) == 0:
        raise ValueError("nonfinite or zero full-record sensitivity")
    counts = np.searchsorted(t, stops, side="left")
    if np.any(counts < 1) or np.any(counts >= len(t)):
        raise ValueError("a truncation time falls outside the reference")
    truncated = accumulated[counts - 1]
    return dict(epsilon_g=abs(truncated - full) / abs(full), g_full=full,
                g_T=truncated, counts=counts, T=t[counts])


def response_curve(t, nominal, frequency, stops):
    """Compare nominal left-sum DFT prefixes with the full record at the same clock."""
    dt = float(t[1]-t[0])
    accumulated = np.cumsum(dt*np.asarray(nominal)*np.exp(-2j*np.pi*frequency*t))
    full = accumulated[-1]
    if not np.isfinite(full) or abs(full) == 0:
        raise ValueError("nonfinite or zero full-record response")
    counts = np.searchsorted(t, stops, side="left")
    if np.any(counts < 1) or np.any(counts >= len(t)):
        raise ValueError("a truncation time falls outside the reference")
    truncated = accumulated[counts-1]
    return dict(epsilon_S=abs(truncated-full)/abs(full), E_full=full, E_T=truncated)


def first_settled_count(epsilon, times, round_trip_time):
    """Return the earliest grid count whose remaining suffix is within 1%."""
    settled = np.logical_and.accumulate((np.asarray(epsilon) <= .01)[::-1])[::-1]
    indices = np.flatnonzero(settled)
    return float(np.asarray(times)[indices[0]]/round_trip_time) if len(indices) else "beyond alphaT 8"


def reference_check(modes, efolds, second_pass):
    """Keep the first-pass stop and label short modes on the second pass."""
    if min(efolds) < 16 and not second_pass:
        return False
    for mode, value in zip(modes, efolds):
        mode["reference_status"] = "valid" if value >= 16 else "cannot judge"
        if value < 16:
            mode["identification_status"] = "cannot judge"
    return True


def identify_fit(rd, t, y, plan, target):
    """Identify one channel using the public API and retain the selected mode and fit trace."""
    model = rd.identify(y[:, None], float(t[1]-t[0]), plan["start"], plan["stop"], freq_max=.2)
    candidates = np.flatnonzero((model.s.imag > 0) & (model.s.real < 0))
    if not len(candidates):
        raise ValueError("no passive positive-frequency mode")
    k = int(candidates[np.argmin(abs(model.s[candidates].imag / (2*np.pi) - target))])
    pole = complex(model.s[k])
    f, alpha = pole.imag/(2*np.pi), -pole.real
    trace_indices = np.unique(np.linspace(plan["start"], plan["stop"]-1, 1800).astype(int))
    trace_t = t[trace_indices]
    fit = np.real(np.exp((trace_t-t[plan["start"]])[:, None] * model.s) @ model.c[:, 0])
    return dict(s=pole, c=complex(model.c[k, 0]), f=f, alpha=alpha, Q=np.pi*f/alpha,
                rank=model.rank, pole_count=len(model.s), n_decimated=model.n_decimated,
                window=plan, trace_t=trace_t, trace_observed=y[trace_indices], trace_fit=fit,
                selected_index=k, poles=model.s, residues=model.c[:, 0])


def memory_plans(rd, t, reproduction):
    """Ask the pinned implementation for its stage-one estimate before identification."""
    plans = []
    dt = float(t[1]-t[0])
    for mode_index, mode in enumerate(reproduction["comparisons"]):
        alpha0 = np.pi * mode["f"] / mode["Q"]
        for window_index, (lo, hi) in enumerate(((2,8), (3,10))):
            bounds = reproduction["source_end"] + np.asarray([lo,hi])/alpha0
            start, stop = map(int, np.searchsorted(t, bounds))
            if stop >= len(t):
                raise ValueError("identification window exceeds the reference")
            factors, kept = rd.decimation_plan(stop-start, dt, .2)
            try:
                rd._check_identification_memory(stop-start, (kept,1), bound=1, pencil_parameter=rd.PENCIL_PARAMETER)
            except rd.IdentificationMemoryRefused as exc:
                needed = exc.needed_bytes
                dimensions = {name:getattr(exc,name) for name in ("n_win","Nd","C","L","M","k")}
            else:
                raise RuntimeError("memory estimator did not return a byte estimate")
            plans.append(dict(mode=mode_index, window=window_index, start=start, stop=stop,
                requested_bounds=bounds, actual_bounds=[t[start],t[stop-1]], alpha0=alpha0,
                factors=factors, stage1_bytes=needed, stage1_GiB=needed/2**30, dimensions=dimensions,
                stage2="Implementation checks its own estimate after rank determination, before residue allocation"))
    return plans


def main():
    'Numerical simulation or post-processing.'
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--second-pass", action="store_true")
    args = parser.parse_args()
    root = args.root
    out = root / ("analysis-" + os.environ["JOB_ID"])
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    reproduction = json.loads((root/"reproduction.json").read_text())
    if not reproduction["comparator_passed"]:
        raise RuntimeError("STOP: comparator check failed")
    import rfx.ringdown as rd
    records, meta = {}, {}
    for name in ("nominal", "plus", "minus"):
        m = json.loads((root/(name+".json")).read_text())
        path = Path(m["directory"])/"record.npz"
        z = np.load(path)
        records[name] = (z["t"], z["ez"])
        meta[name] = dict(**m, record_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if str(z["meep_version"]) != "1.34.0" or str(z["numpy_version"]) != "1.26.4":
            raise ValueError("unexpected acquisition versions")
    t, nominal = records["nominal"]
    for ti, yi in records.values():
        if not np.array_equal(ti,t) or not np.isfinite(yi).all():
            raise ValueError("records have different native clocks or nonfinite fields")
    if [meta[n]["p"] for n in ("nominal","plus","minus")] != [0,1e-5,-1e-5]:
        raise ValueError("unexpected finite-difference parameter")
    common = dict(formulas=FORMULAS, acquisition=meta, reproduction=reproduction,
                  analysis_numpy_version=np.__version__, meep_version="1.34.0", numpy_version="1.26.4",
                  second_pass=args.second_pass, analysis_job=os.environ["JOB_ID"], rfx_commit=os.environ["N7_RFX_COMMIT"],
                  source_commit=os.environ["N7_SOURCE_COMMIT"], verdict=EMPTY_NOTE)
    plans = memory_plans(rd,t,reproduction)
    write(out/"memory_plan.json",dict(**common,plans=plans,limit_GiB=32))
    print(json.dumps(clean(plans),allow_nan=False),flush=True)
    if max(p["stage1_bytes"] for p in plans) > 32*2**30:
        write(out/"stop.json",dict(**common,reason="declared identification memory estimate exceeds 32 GiB",plans=plans))
        raise SystemExit(2)
    rd.IDENTIFY_MEMORY_BOUND_BYTES = 32*2**30
    fits, modes = [], []
    for k, comparison in enumerate(reproduction["comparisons"]):
        pair = [identify_fit(rd,t,nominal,p,comparison["f"]) for p in plans if p["mode"] == k]
        fits.append(pair)
        relative = {key:abs(pair[1][key]/pair[0][key]-1) for key in ("f","Q","alpha")}
        modes.append(dict(index=k, windows=pair, window_relative_difference=relative,
                          identification_status="valid" if relative["alpha"] <= .0025 else "cannot judge"))
        write(out/"identification.json",dict(**common,modes=modes))
        print("identified", k, clean([(r["f"],r["Q"],r["alpha"]) for r in pair]),flush=True)
    reference_efolds = [(t[-1]-reproduction["source_end"])*m[0]["alpha"] for m in fits]
    write(out/"reference_check.json",dict(**common,alphaT_after_source=reference_efolds,minimum=16))
    if not reference_check(modes, reference_efolds, args.second_pass):
        write(out/"stop.json",dict(**common,reason="reference fails alphaT >=16",alphaT_after_source=reference_efolds))
        raise SystemExit(2)
    frequencies = np.asarray([pair[0]["f"] for pair in fits])
    fsr = np.diff(frequencies)
    rtt = 1/np.asarray([fsr[0],np.mean(fsr),fsr[-1]])
    curves = []
    plus, minus = records["plus"][1], records["minus"][1]
    for k, pair in enumerate(fits):
        if modes[k]["reference_status"] == "cannot judge":
            continue
        fit = pair[0]
        alpha = fit["alpha"]
        curve = sensitivity_curve(t,plus,minus,1e-5,fit["f"],np.linspace(1,8,141)/alpha)
        curve.update(response_curve(t,nominal,fit["f"],np.linspace(1,8,141)/alpha))
        curve.update(first_epsilon_g_1pct=first_settled_count(curve["epsilon_g"],curve["T"],rtt[k]),
                     first_epsilon_S_1pct=first_settled_count(curve["epsilon_S"],curve["T"],rtt[k]),
                     N_1pct=6.64/(alpha*rtt[k]), N_S_1pct=4.61/(alpha*rtt[k]))
        u = alpha*curve["T"]
        estimate = (1+u)*np.exp(-u)
        fd = np.exp(alpha*reproduction["source_t_p"])*(1+u-alpha*reproduction["source_t_p"])/(1+u)
        ratio = curve["epsilon_g"]/estimate
        pa = u <= 5 + alpha*(t[1]-t[0])
        deviation = abs(ratio[pa]-1)
        worst = int(np.flatnonzero(pa)[np.argmax(deviation)])
        curve.update(mode=k, kind="resonance", frequency=fit["f"], alpha=alpha, Q=fit["Q"],
            alphaT=u, exp_minus_alphaT=np.exp(-u), estimate=estimate, ratio=ratio,F_D=fd,ratio_over_F_D=ratio/fd,
            round_trip_time=rtt[k],round_trips=curve["T"]/rtt[k],
            identification_status=modes[k]["identification_status"],
            P_a_read=dict(Q_at_least_500=fit["Q"]>=500,largest_departure=float(max(deviation)),
                minimum_ratio=float(min(ratio[pa])),maximum_ratio=float(max(ratio[pa])),
                worst_index=worst,worst_T=curve["T"][worst],worst_round_trips=curve["T"][worst]/rtt[k],verdict=EMPTY_NOTE))
        if fit["Q"] >= 500 and max(deviation) > .04:
            perturbations = [identify_fit(rd,t,records[name][1],pair[0]["window"],fit["f"]) for name in ("plus","minus")]
            tp = reproduction["source_t_p"]
            rp = fit["c"]*np.exp(fit["s"]*(tp-t[fit["window"]["start"]]))
            shifted = [p["c"]*np.exp(p["s"]*(tp-t[p["window"]["start"]])) for p in perturbations]
            ds = (perturbations[0]["s"]-perturbations[1]["s"])/(2e-5)
            dlnr = (shifted[0]-shifted[1])/(2e-5*rp)
            shares = []
            for j,s in enumerate(fit["poles"]):
                terms=[]
                for p in perturbations:
                    kk=int(np.argmin(abs(p["poles"]-s)))
                    sp=p["poles"][kk]
                    r0=p["residues"][kk]*np.exp(-sp*t[p["window"]["start"]])
                    terms.append(r0*(t[1]-t[0])/(-np.expm1((sp-2j*np.pi*fit["f"])*(t[1]-t[0]))))
                gmode=(terms[0]-terms[1])/(2e-5)
                shares.append(dict(f=s.imag/(2*np.pi),alpha=-s.real,g_mode=gmode,abs_share=abs(gmode/curve["g_full"])))
            curve["departure_diagnostics"]=dict(kappap=1/(1+alpha*dlnr/ds),ds_dp=ds,dlnrp_dp=dlnr,neighbour_shares=shares,perturbed_fits=perturbations)
        curves.append(curve)
    for j,f in enumerate((frequencies[:-1]+frequencies[1:])/2):
        distance=abs(frequencies-f)
        nearest=int(np.flatnonzero(distance<=distance.min()*(1+1e-9))[0])
        if modes[nearest]["reference_status"] == "cannot judge":
            continue
        alpha=fits[nearest][0]["alpha"]
        curve=sensitivity_curve(t,plus,minus,1e-5,float(f),np.linspace(1,8,141)/alpha)
        u=alpha*curve["T"];estimate=(1+u)*np.exp(-u)
        curve.update(kind="midpoint",index=j,frequency=f,nearest_mode=nearest,alphaT=u,estimate=estimate,
                     ratio=curve["epsilon_g"]/estimate,round_trips=curve["T"]/rtt[nearest],verdict=EMPTY_NOTE)
        curves.append(curve)
    spectrum_f=np.fft.rfftfreq(len(t),t[1]-t[0])
    spectrum=abs(np.fft.rfft(nominal))*(t[1]-t[0])
    band=(spectrum_f>=.1)&(spectrum_f<=.2)
    spectrum_f,spectrum=spectrum_f[band],spectrum[band]
    result=dict(**common,modes=modes,curves=curves,fsr=fsr,round_trip_times=rtt,
                reference_efolds=reference_efolds,spectrum=dict(f=spectrum_f,amplitude=spectrum),
                analysis_wall_s=time.monotonic()-started)
    write(out/"analysis.json",result)
    with (out/"curves.csv").open("w",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["kind","frequency","T","alphaT","round_trips","epsilon_g","estimate","ratio","epsilon_S","exp_minus_alphaT"])
        for c in curves:
            writer.writerows(zip([c["kind"]]*len(c["T"]),[c["frequency"]]*len(c["T"]),c["T"],c["alphaT"],c["round_trips"],c["epsilon_g"],c["estimate"],c["ratio"],c.get("epsilon_S",[""]*len(c["T"])),c.get("exp_minus_alphaT",[""]*len(c["T"]))))
    write(root/"analysis.json",dict(directory=str(out),analysis_job=os.environ["JOB_ID"]))
    print("analysis output",out,flush=True)


if __name__ == "__main__":
    main()
