"""Build the openEMS patch directly from a separately supplied checkout.

Use the tutorial at openEMS commit 2000574e. No tutorial source is distributed
here. Its build block is read at runtime; epsilon changes after conductivity
has been calculated, exactly as in the finite-difference runs.
"""
import ast
import math
import os
import re
import importlib.util
import time
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import textwrap
import numpy as np

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--openems-checkout', type=Path)
_options, _rest = _parser.parse_known_args()
sys.argv[1:] = _rest
_EXPECTED_COMMIT = '2000574e8785667a4ad107ad32a304a5034d872a'
_EXPECTED_SHA256 = '33017faa27dc22134fe56964b5cb56623c4043916df01921f27ee54ad1b6a79a'


def tutorial_source():
    if _options.openems_checkout is None:
        _parser.error('required input path: --openems-checkout')
    checkout = _options.openems_checkout
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != _EXPECTED_COMMIT:
        raise ValueError('openEMS checkout is not at the required commit')
    path = checkout/'python/Tutorials/Simple_Patch_Antenna.py'
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _EXPECTED_SHA256:
        raise ValueError('tutorial SHA-256 differs from the simulation input')
    return source.decode()


def _build_stage_a_tutorial(ContinuousStructure, openEMS, *, nrts, end_criteria, theta=0.):
    from openEMS.physical_constants import C0, EPS0
    source = ''.join(tutorial_source().splitlines(keepends=True)[27:104])
    constructor = 'openEMS(NrTS=30000, EndCriteria=1e-4)'
    if source.count(constructor) != 1:
        raise ValueError('tutorial constructor does not match')
    source = source.replace(constructor, 'openEMS(**kw)')
    conductivity = 'substrate_kappa  = 1e-3 * 2*np.pi*2.45e9 * EPS0*substrate_epsR'
    if source.count(conductivity) != 1:
        raise ValueError('tutorial conductivity does not match')
    source = source.replace(conductivity, conductivity+'\nsubstrate_epsR = float(substrate_epsR*np.exp(theta))')
    namespace = dict(np=np, C0=C0, EPS0=EPS0, ContinuousStructure=ContinuousStructure,
                     openEMS=openEMS, theta=theta, kw={})
    if nrts is not None:
        namespace['kw']['NrTS'] = nrts
    if end_criteria is not None:
        namespace['kw']['EndCriteria'] = end_criteria
    exec(compile(source, '<patch tutorial build>', 'exec'), namespace)
    return namespace['FDTD'], namespace['port'], namespace['nf2ff']


def _tutorial_source_in_image():
    source = tutorial_source().encode()
    return {'matches': hashlib.sha256(source).hexdigest() == _EXPECTED_SHA256,
            'sha256': hashlib.sha256(source).hexdigest()}


def _tutorial_source_refusal(info):
    return None if info['matches'] else 'tutorial differs from the simulation input'



def _load_tutorial_gate():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _paths import source_checkout
    path = source_checkout()/'tests/crossval/_openems_tutorial_gate.py'
    spec = importlib.util.spec_from_file_location('_public_openems_gate', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_gate = _load_tutorial_gate()


def _copy_proof_a():
    source = tutorial_source()
    conductivity = 'substrate_kappa  = 1e-3 * 2*np.pi*2.45e9 * EPS0*substrate_epsR'
    return {'matches': source.count(conductivity) == 1 and
            source.count('openEMS(NrTS=30000, EndCriteria=1e-4)') == 1}

_smooth_estimate = _gate._smooth_estimate

_smooth_estimate = _gate._smooth_estimate

PASSIVITY_TOL = _gate.PASSIVITY_TOL

C0 = 2.99792458e8

def f_tm010_tl_model(eps_r: float, h: float, length: float, width: float,
                     c0: float = C0) -> tuple:
    """TM010 of a rectangular patch, transmission-line model.

    The retired script's ``f_res_analytic`` (Balanis, Antenna Theory ch. 14):
    Hammerstad's eps_eff and his fringing extension dL at each radiating edge,
    f = c0 / (2 (L + 2 dL) sqrt(eps_eff)). Returns (f, eps_eff, dL).
    """
    eps_eff = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 12 * h / width) ** -0.5
    dl = 0.412 * h * ((eps_eff + 0.3) * (width / h + 0.264)) / \
        ((eps_eff - 0.258) * (width / h + 0.8))
    return c0 / (2 * (length + 2 * dl) * math.sqrt(eps_eff)), eps_eff, dl

A_F0_HZ = 2e9

A_FC_HZ = 1e9

A_REAL_NRTS = 30000

A_REAL_END_CRITERIA = 1e-4

A_N_FREQS = 401

A_UNIT_M = 1e-3

A_PATCH_RESONANT_LENGTH_M = 32e-3

A_PATCH_WIDTH_M = 40e-3

A_SUB_EPS_R = 3.38

A_SUB_H_M = 1.524e-3

A_FARFIELD_THETA = (-180.0, 180.0, 2.0)

A_FARFIELD_PHI = (0.0, 90.0)

A_FARFIELD_CENTER = (0, 0, 1e-3)

F_TM010_TUTORIAL_HZ = f_tm010_tl_model(A_SUB_EPS_R, A_SUB_H_M, A_PATCH_RESONANT_LENGTH_M,
                                       A_PATCH_WIDTH_M)[0]

def stage_a_freqs_hz() -> np.ndarray:
    """The tutorial's own CalcPort grid: linspace(max(1e9, f0-fc), f0+fc, 401)."""
    return np.linspace(max(1e9, A_F0_HZ - A_FC_HZ), A_F0_HZ + A_FC_HZ, A_N_FREQS)

STAGE_A_BAND_HZ = (max(1e9, A_F0_HZ - A_FC_HZ), A_F0_HZ + A_FC_HZ)

STAGE_A_DOCUMENTED = {
    "what": ("the |S11| and input-impedance figures on openEMS's documentation page "
             "for this tutorial; the tutorial file itself prints no number"),
    "page": "python/doc/Tutorials/Simple_Patch_Antenna.rst (at A_TUTORIAL_OPENEMS_COMMIT)",
    "s11_figure": "python/doc/Tutorials/images/Simp_Patch_S11.png",
    "s11_figure_sha256": "51c2a4ec50504c91585999455e3f38ae9ac9d09b3d678ea311cb7ed90d7e5973",
    "zin_figure": "python/doc/Tutorials/images/Simp_Patch_Zin.png",
    "zin_figure_sha256": "844772c8650cd9a1fecebe899df8bd317ea3e51a6f66be0202f1554238cd31d6",
    "figures_committed_in": (''),
    "figure_script": (''),
    "figure_script_differences": [
        "x lines: the 2016 script adds x = feed_pos (-6 mm) explicitly with the box "
        "edges; the pinned script adds it through the port's edges2grid='xy', which "
        "also adds y = 0 (the 2016 port call passed edges2grid='all')",
        "ground: the 2016 script passes edges2grid='all' to the ground box; the "
        "pinned script calls FDTD.AddEdges2Grid(dirs='xy', properties=gnd)",
        "patch edges: the 2016 script calls pb.AddEdges2Grid('xy', "
        "metal_edge_res=mesh_res/2) on the box, the pinned script "
        "FDTD.AddEdges2Grid(dirs='xy', properties=patch, metal_edge_res=mesh_res/2) "
        "-- the same rule in the newer API",
        "not geometry: Run(verbose=3) vs Run(); pylab vs matplotlib; the Dmax dB fix "
        "of 2023 in the pattern plot",
    ],
    "read_how": ("pixel coordinates of the S11 figure: x axis 1.0 GHz at column 100 and "
                 "3.0 GHz at column 720 (3.23 MHz per pixel); y axis +5 dB at row 60 "
                 "and -30 dB at row 540 (0.073 dB per pixel); grid lines excluded; the "
                 "black curve's lowest pixels are columns 542-545 at rows 495-496. "
                 "Zin figure: same x axis, y axis 60 ohm at row 60 and -20 ohm at row "
                 "540; the black curve's highest pixels are columns 541-542 at row 118"),
    "f_dip_hz": 2.430e9,
    "f_dip_read_half_width_hz": 0.005e9,
    "depth_db": -26.8,
    "minus10db_span_hz": [2.410e9, 2.452e9],
    "re_zin_peak_ohm": 50.3,
    "re_zin_peak_f_hz": 2.424e9,
}

STAGE_A_WINDOW_REL = 0.01

STAGE_A_MAX_DEPTH_DB = -10.0

def stage_a_gate_verdict(f_res_hz: float, depth_db: float) -> dict:
    """The reproduce gate: the documented frequency AND an actual dip.

    Pure arithmetic, so --self-check and the tests can plant curves at it.
    """
    f_doc = STAGE_A_DOCUMENTED["f_dip_hz"]
    lo = f_doc * (1.0 - STAGE_A_WINDOW_REL)
    hi = f_doc * (1.0 + STAGE_A_WINDOW_REL)
    f_ok = bool(lo <= f_res_hz <= hi)
    depth_ok = bool(depth_db <= STAGE_A_MAX_DEPTH_DB)
    return {
        "measured_f_hz": float(f_res_hz),
        "measured_depth_db": float(depth_db),
        "documented_f_hz": float(f_doc),
        "deviation_pct": (float(f_res_hz) - f_doc) / f_doc * 100.0,
        "window_hz": [lo, hi],
        "window_rel": STAGE_A_WINDOW_REL,
        "max_depth_db": STAGE_A_MAX_DEPTH_DB,
        "tl_model_f_hz": float(F_TM010_TUTORIAL_HZ),
        "measured_over_tl_model": float(f_res_hz) / F_TM010_TUTORIAL_HZ,
        "f_ok": f_ok,
        "depth_ok": depth_ok,
        "passed": bool(f_ok and depth_ok),
    }

def _thirds(lo: float, hi: float, res: float) -> list:
    """openEMS's metal-edge pair at both edges of [lo, hi].

    The rule in openEMS's ``automesh.mesh_hint_from_box`` (pinned build): with
    mer = [-1, 2] / 3 * res, the lines lo - mer[0], lo - mer[1], hi + mer[0],
    hi + mer[1] -- a third of ``res`` inside the metal, two thirds outside, and
    no line on the edge. Written the same way so the values are bit-identical.
    """
    mer = np.array([-1.0, 2.0]) / 3.0 * res
    if hi - lo <= res:
        return [lo, hi]
    return [lo - mer[0], lo - mer[1], hi + mer[0], hi + mer[1]]

MINUS10_DB = -10.0

_AXES = {"x": 0, "y": 1, "z": 2}

_AXIS_NAMES = ("x", "y", "z")

def _axis(d) -> int:
    return _AXES[d] if isinstance(d, str) else int(d)

def _multi_dirs(dirs) -> list:
    if dirs == "all":
        return [0, 1, 2]
    return [_AXES[c] for c in dirs]

def _csxcad_unique(lines, tol: float = 1e-7) -> np.ndarray:
    """CSXCAD's near-duplicate rule (``Unique`` in SmoothMeshLines.py, CSXCAD
    ), re-implemented: after an exact unique, a line whose gap to the
    NEXT line is below ``tol`` x the mean gap is deleted -- the LOWER line of the
    pair. That is the rule that deletes the port's y = 0 line when a comb line
    sits at 6.4e-14 mm above it."""
    l = np.unique(np.asarray(lines, dtype=float))
    if l.size < 2:
        return l
    d = np.diff(l)
    idx = np.where(d < np.mean(d) * tol)[0]
    return np.delete(l, idx) if idx.size else l

def _estimate_smooth(lines, max_res, ratio=1.5):
    """The fallback: CSXCAD's near-duplicate rule, even subdivision, the rule again."""
    return _csxcad_unique(_smooth_estimate(_csxcad_unique(lines), max_res))

def _smoothing():
    """(SmoothMeshLines, where it came from).

    CSXCAD's own function when the package imports (the job's image), else the
    file named by RFX_CSXCAD_SMOOTHMESHLINES (for example SmoothMeshLines.py
    taken from the pinned image), else the estimate.
    """
    try:
        from CSXCAD.SmoothMeshLines import SmoothMeshLines as fn
        return fn, "CSXCAD.SmoothMeshLines, imported from the installed CSXCAD"
    except Exception:
        pass
    path = os.environ.get("RFX_CSXCAD_SMOOTHMESHLINES")
    if path:
        spec = importlib.util.spec_from_file_location("_rfx_csxcad_smoothmeshlines", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return mod.SmoothMeshLines, f"CSXCAD SmoothMeshLines.py loaded from {path} (sha256 {sha[:16]}...)"
    return _estimate_smooth, ("ESTIMATE: CSXCAD is not importable here and "
                              "RFX_CSXCAD_SMOOTHMESHLINES is not set; explicit lines "
                              "and CSXCAD's near-duplicate rule are exact, the lines "
                              "added in the gaps are not")

class _PlanGrid:
    """CSXCAD's CSRectGrid, as far as the builders use it."""

    def __init__(self, smooth):
        self._lines = {0: [], 1: [], 2: []}
        self._smooth = smooth
        self.unit = None

    def SetDeltaUnit(self, unit):
        self.unit = unit

    def GetDeltaUnit(self):
        return self.unit

    def AddLine(self, d, v):
        self._lines[_axis(d)].extend(np.atleast_1d(np.asarray(v, dtype=float)).tolist())

    def SetLines(self, d, v):
        self._lines[_axis(d)] = np.atleast_1d(np.asarray(v, dtype=float)).tolist()

    def GetLines(self, d, do_sort=True):
        return np.unique(np.asarray(self._lines[_axis(d)], dtype=float))

    def SmoothMeshLines(self, d, max_res, ratio=1.5):
        for n in ((0, 1, 2) if d == "all" else (_axis(d),)):
            self._lines[n] = np.asarray(self._smooth(self.GetLines(n), max_res, ratio),
                                        dtype=float).tolist()

class _PlanProperty:
    def __init__(self, name, **kw):
        self.name, self.kw, self.boxes = name, dict(kw), []

    def AddBox(self, *args, **kw):
        start = kw.get("start", args[0] if len(args) > 0 else None)
        stop = kw.get("stop", args[1] if len(args) > 1 else None)
        self.boxes.append((np.asarray(start, dtype=float), np.asarray(stop, dtype=float)))

class _PlanCSX:
    def __init__(self, smooth):
        self.grid = _PlanGrid(smooth)
        self.properties = []

    def GetGrid(self):
        return self.grid

    def AddMetal(self, name):
        prop = _PlanProperty(name, metal=True)
        self.properties.append(prop)
        return prop

    def AddMaterial(self, name, **kw):
        prop = _PlanProperty(name, **kw)
        self.properties.append(prop)
        return prop

class _PlanBox:
    def __init__(self, start, stop):
        self.start, self.stop = np.asarray(start, dtype=float), np.asarray(stop, dtype=float)

class _PlanFDTD:
    """openEMS's python class, as far as the builders use it."""

    def __init__(self, **kw):
        self.kw = dict(kw)
        self.csx = None
        self.boundary = None
        self.excite = None
        self.ports = []

    def SetGaussExcite(self, f0, fc):
        self.excite = (f0, fc)

    def SetBoundaryCond(self, bc):
        self.boundary = list(bc)

    def SetCSX(self, csx):
        self.csx = csx

    def AddEdges2Grid(self, dirs, primitives=None, properties=None, **kw):
        res = kw.get("metal_edge_res")
        for start, stop in properties.boxes:
            lo, hi = np.fmin(start, stop), np.fmax(start, stop)
            for n in _multi_dirs(dirs):
                if res is not None and hi[n] - lo[n] > res:
                    self.csx.grid.AddLine(n, _thirds(lo[n], hi[n], res))
                elif hi[n] - lo[n]:
                    self.csx.grid.AddLine(n, [lo[n], hi[n]])
                else:
                    self.csx.grid.AddLine(n, [lo[n]])

    def AddLumpedPort(self, port_nr, R, start, stop, p_dir, excite=0, **kw):
        edges2grid = kw.get("edges2grid")
        if edges2grid is not None:
            for n in _multi_dirs(edges2grid):
                self.csx.grid.AddLine(n, start[n])
                if start[n] != stop[n]:
                    self.csx.grid.AddLine(n, stop[n])
        port = {"number": port_nr, "R": R, "start": [float(v) for v in start],
                "stop": [float(v) for v in stop], "direction": p_dir, "excite": excite}
        self.ports.append(port)
        return port

    def CreateNF2FFBox(self, name="nf2ff"):
        size = []
        for bc in self.boundary:
            if isinstance(bc, str) and bc.startswith("PML_"):
                size.append(int(bc[4:]) + 1)
            elif bc == "MUR":
                size.append(2)
            else:
                size.append(0)
        start, stop = [], []
        for n in range(3):
            lines = self.csx.grid.GetLines(n)
            start.append(float(lines[size[2 * n]]))
            stop.append(float(lines[-size[2 * n + 1] - 1]))
        return _PlanBox(start, stop)

def _realize(build) -> dict:
    """Run ``build(ContinuousStructure, openEMS)`` against the stand-in."""
    import functools
    import types

    smooth, source = _smoothing()
    injected = []
    try:
        import openEMS.physical_constants  # noqa: F401  (the real one, in the image)
    except Exception:
        pkg = types.ModuleType("openEMS")
        pc = types.ModuleType("openEMS.physical_constants")
        pc.C0 = 299792458                      # openEMS python/openEMS/physical_constants.py
        pc.MUE0 = 4e-7 * np.pi
        pc.EPS0 = 1 / (pc.MUE0 * pc.C0 ** 2)
        pkg.physical_constants = pc
        for key, mod in (("openEMS", pkg), ("openEMS.physical_constants", pc)):
            if key not in sys.modules:
                sys.modules[key] = mod
                injected.append(key)
    try:
        fdtd, port, nf2ff = build(functools.partial(_PlanCSX, smooth), _PlanFDTD)
    finally:
        for key in injected:
            sys.modules.pop(key, None)
    lines = {ax: fdtd.csx.grid.GetLines(ax) for ax in _AXIS_NAMES}
    return {
        "lines": lines,
        "kw": dict(fdtd.kw),
        "boundary": fdtd.boundary,
        "excite": fdtd.excite,
        "ports": fdtd.ports,
        "materials": {p.name: dict(p.kw) for p in fdtd.csx.properties},
        "nf2ff_box": None if nf2ff is None else {"start": list(nf2ff.start),
                                                 "stop": list(nf2ff.stop)},
        "unit": fdtd.csx.grid.unit,
        "smoothing": source,
    }

def _line_spec_a() -> dict:
    """The tutorial's own port, thirds-rule, ground and substrate lines."""
    C0_oems = 299792458
    mesh_res = C0_oems / (A_F0_HZ + A_FC_HZ) / 1e-3 / 20
    required = [("x", "probe port x", -6), ("y", "probe port y", 0)]
    for ax, half in (("x", 32 / 2), ("y", 40 / 2)):
        lo_in, lo_out, hi_in, hi_out = _thirds(-half, half, mesh_res / 2)
        required += [(ax, f"patch {ax}- edge, thirds-rule line inside the metal", lo_in),
                     (ax, f"patch {ax}- edge, thirds-rule line outside", lo_out),
                     (ax, f"patch {ax}+ edge, thirds-rule line inside the metal", hi_in),
                     (ax, f"patch {ax}+ edge, thirds-rule line outside", hi_out)]
    required += [("x", "ground x- edge", -60 / 2), ("x", "ground x+ edge", 60 / 2),
                 ("y", "ground y- edge", -60 / 2), ("y", "ground y+ edge", 60 / 2),
                 ("z", "ground plane, z = 0", 0.0), ("z", "patch plane, z = h", 1.524)]
    return {"required": required, "absorber_faces": [], "protected": [],
            "clearance_mm": None, "substrate": (1.524, 4),
            "edges": {"x": (-16.0, 16.0), "y": (-20.0, 20.0)}, "port_xy": (-6.0, 0.0),
            "window_mm": mesh_res}

def _line_check(lines, spec: dict) -> dict:
    """openEMS reference calculation."""
    failures, rows = [], []
    for ax, name, value in spec["required"]:
        l = np.asarray(lines[ax], dtype=float)
        k = int(np.argmin(np.abs(l - value)))
        hit = bool(np.any(l == value))
        rows.append({"axis": ax, "what": name, "declared_mm": float(value),
                     "nearest_line_mm": float(l[k]), "exact": hit})
        if not hit:
            failures.append(f"{name}: no realized {ax} line at {float(value)!r} mm (nearest "
                            f"{float(l[k])!r}, {abs(float(l[k]) - float(value)):.3e} mm away)")
    for ax, lo, hi, n in spec["absorber_faces"]:
        l = np.asarray(lines[ax], dtype=float)
        ok = bool(l.size > 2 * n + 1 and l[n] == lo and l[-1 - n] == hi)
        rows.append({"axis": ax, "what": f"absorber inner faces (line {n} from each end)",
                     "declared_mm": [lo, hi],
                     "realized_mm": [float(l[n]), float(l[-1 - n])] if l.size > 2 * n + 1 else None,
                     "exact": ok})
        if not ok:
            failures.append(f"absorber inner faces on {ax}: lines {n} and -{n + 1} are not "
                            f"{lo!r} / {hi!r} mm")
    if spec["clearance_mm"] is not None:
        tol = spec["clearance_mm"] * (1.0 - 1e-9)
        for ax, name, value in spec["protected"]:
            l = np.asarray(lines[ax], dtype=float)
            others = l[l != value]
            gap = float(np.min(np.abs(others - value)))
            ok = bool(gap >= tol)
            rows.append({"axis": ax, "what": f"nearest other line to: {name}",
                         "gap_mm": gap, "clearance_mm": float(spec["clearance_mm"]), "ok": ok})
            if not ok:
                failures.append(f"{name}: another {ax} line sits {gap:.4f} mm away, closer than "
                                f"{spec['clearance_mm']:.4f} mm")
    h, n_sub = spec["substrate"]
    z = np.asarray(lines["z"], dtype=float)
    got = int(np.sum((z >= 0.0) & (z <= h))) - 1
    rows.append({"axis": "z", "what": "substrate cells", "declared": n_sub, "realized": got,
                 "exact": got == n_sub})
    if got != n_sub:
        failures.append(f"the substrate carries {got} z cells, not {n_sub}")
    return {"passed": not failures, "failures": failures, "rows": rows}

def _lines_near(lines, value: float, window: float) -> list:
    l = np.asarray(lines, dtype=float)
    return [float(v) for v in l[np.abs(l - value) <= window]]

def _adjacent_ratio(lines) -> dict:
    """The worst ratio of two neighbouring cells, larger over smaller, and where."""
    d = np.diff(np.asarray(lines, dtype=float))
    r = np.maximum(d[1:] / d[:-1], d[:-1] / d[1:])
    k = int(np.argmax(r))
    return {"ratio": float(r[k]), "at_line_mm": float(np.asarray(lines)[k + 1]),
            "cells_mm": [float(d[k]), float(d[k + 1])]}

def _smallest_cell(lines) -> dict:
    d = np.diff(np.asarray(lines, dtype=float))
    k = int(np.argmin(d))
    return {"mm": float(d[k]), "between_mm": [float(lines[k]), float(lines[k + 1])]}

def _cfl_dt_s(lines: dict, unit_m: float) -> float:
    """Vacuum CFL limit of the smallest cell per axis (openEMS automesh's estimate)."""
    inv = sum(float(np.min(np.diff(lines[ax]))) ** -2 for ax in _AXIS_NAMES)
    return unit_m / (C0 * math.sqrt(inv))

PLAN_SPEED_MC_PER_S = 200.0
SMOKE_NRTS, SMOKE_END_CRITERIA = 200, 0.0

def _pulse_length_s(fc_hz: float) -> float:
    """openEMS's Gaussian pulse length, 2 * 9 / (2 pi fc) (FDTD/excitation.cpp)."""
    return 2.0 * 9.0 / (2.0 * math.pi * fc_hz)

def _mesh_summary(lines: dict, unit_m: float) -> dict:
    n = {ax: int(np.asarray(lines[ax]).size) for ax in _AXIS_NAMES}
    return {
        "lines": n,
        "cells": int(np.prod([n[ax] - 1 for ax in _AXIS_NAMES])),
        "line_product": int(np.prod([n[ax] for ax in _AXIS_NAMES])),
        "smallest_cell": {ax: _smallest_cell(lines[ax]) for ax in _AXIS_NAMES},
        "worst_adjacent_ratio": {ax: _adjacent_ratio(lines[ax]) for ax in _AXIS_NAMES},
        "cfl_dt_s": _cfl_dt_s(lines, unit_m),
    }

def _edge_table(lines: dict, spec: dict) -> dict:
    """The realized lines within ``window`` of each patch edge and of the port."""
    w = spec["window_mm"]
    out = {}
    for ax in ("x", "y"):
        lo, hi = spec["edges"][ax]
        out[f"patch {ax}-"] = _lines_near(lines[ax], lo, w)
        out[f"patch {ax}+"] = _lines_near(lines[ax], hi, w)
    out["port x"] = _lines_near(lines["x"], spec["port_xy"][0], w)
    out["port y"] = _lines_near(lines["y"], spec["port_xy"][1], w)
    return out

def _plan_a() -> dict:
    real = _realize(lambda CSX, O: _build_stage_a_tutorial(
        CSX, O, nrts=A_REAL_NRTS, end_criteria=A_REAL_END_CRITERIA))
    spec = _line_spec_a()
    summary = _mesh_summary(real["lines"], A_UNIT_M)
    return {
        "label": "stage_a",
        "mesh_res_mm": float(C0 / (A_F0_HZ + A_FC_HZ) / A_UNIT_M / 20),
        "stand_in": {k: real[k] for k in ("kw", "boundary", "excite", "ports", "materials",
                                          "nf2ff_box", "unit")},
        "smoothing": real["smoothing"],
        "mesh": summary,
        "line_check": _line_check(real["lines"], spec),
        "edge_table": _edge_table(real["lines"], spec),
        "cap_covers_s": A_REAL_NRTS * summary["cfl_dt_s"],
        "pulse_s": _pulse_length_s(A_FC_HZ),
        "planned_steps": A_REAL_NRTS,
        "planned_cost_s": summary["cells"] * A_REAL_NRTS / (PLAN_SPEED_MC_PER_S * 1e6),
        "_lines": real["lines"],
    }

def _plan_for_record(plan: dict) -> dict:
    """openEMS reference calculation."""
    import json

    return json.loads(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")},
                                 default=float))

def _tutorial_pick(freqs_hz, s11) -> dict:
    """The tutorial's own resonance pick, its line 137, verbatim in effect."""
    f = np.asarray(freqs_hz, dtype=float)
    s11_dB = 20.0 * np.log10(np.abs(np.asarray(s11)))
    idx = np.where((s11_dB < -10) & (s11_dB == np.min(s11_dB)))[0]
    rule = tutorial_source().splitlines()[136]
    if not len(idx) == 1:
        return {"f_hz": None, "rule": rule,
                "note": "no single bin is both the minimum and below -10 dB; the tutorial "
                        "prints 'No resonance frequency found' and computes no far field"}
    return {"f_hz": float(f[idx[0]]), "s11_db": float(s11_dB[idx[0]]), "rule": rule}

def _one_port_features(sf, band_hz, *, with_tutorial_pick: bool = False):
    """The |S11| minimum in ``band_hz`` and what goes with it."""
    lo, hi = band_hz[0] / 1e9, band_hz[1] / 1e9

    def features(freqs_hz, s11, zin) -> dict:
        f_ghz = np.asarray(freqs_hz, dtype=float) / 1e9
        mag = np.abs(np.asarray(s11))
        zin = np.asarray(zin, dtype=np.complex128)
        out: dict = {}
        try:
            r = sf.refined_extremum(f_ghz, mag, lo, hi, transform="log")
            res = {
                "bin_f_ghz": float(r["bin_f"]),
                "refined_f_ghz": float(r["refined_f"]),
                "depth_db": float(r["depth_db"]),
                "sub_bin_shift_bins": float(r["sub_bin_shift"]),
                "bin_width_ghz": float(r["bin_width"]),
                "index": int(r["index"]),
                "band_ghz": [lo, hi],
                "estimator": "validation/crossval/comparators/spectral_features.py::"
                             "refined_extremum, transform='log'",
            }
            hg = sf.half_grid_witness(f_ghz, mag, lo, hi, transform="log")
            res["half_grid_witness"] = {
                "refined_ghz": [float(v) for v in hg["refined"]],
                "spread_mhz": float(hg["spread"]) * 1e3,
                "spread_bins": float(hg["spread_bins"]),
            }
            band = sf.band_at_level(f_ghz, mag, MINUS10_DB, r["index"])
            if band is None:
                res["band_minus10db"] = None
            else:
                f_lo, f_hi, n_bins = band
                res["band_minus10db"] = {
                    "f_lo_ghz": float(f_lo), "f_hi_ghz": float(f_hi),
                    "width_mhz": float(f_hi - f_lo) * 1e3,
                    "fractional_pct": float(f_hi - f_lo) / float(r["refined_f"]) * 100.0,
                    "n_bins": int(n_bins),
                    "reaches_grid_edge": bool(f_lo <= f_ghz[0] or f_hi >= f_ghz[-1]),
                    "estimator": "spectral_features.py::band_at_level, linear in dB",
                }
            res["zin_at_refined_ohm"] = {
                "re": float(np.interp(r["refined_f"], f_ghz, zin.real)),
                "im": float(np.interp(r["refined_f"], f_ghz, zin.imag)),
                "how": "linear interpolation of Re and Im between the bracketing bins",
            }
            res["zin_at_bin_ohm"] = {"re": float(zin.real[r["index"]]),
                                     "im": float(zin.imag[r["index"]])}
            in_band = np.where((f_ghz >= lo) & (f_ghz <= hi))[0]
            k = int(in_band[int(np.argmax(zin.real[in_band]))])
            res["re_zin_peak"] = {"f_ghz": float(f_ghz[k]), "ohm": float(zin.real[k])}
            out["resonance"] = res
        except Exception as exc:
            out["resonance"] = {"error": repr(exc)}
        if with_tutorial_pick:
            out["tutorial_pick"] = _tutorial_pick(np.asarray(freqs_hz, dtype=float), s11)
        return out
    return features

_PROGRESS_LINE_RE = re.compile(
    r"Timestep:\s*(\d+).*?Energy:.*?\(\s*(-?\s*(?:[0-9]*\.?[0-9]+|inf|nan))\s*dB\s*\)",
    re.IGNORECASE)

_NYQUIST_RE = re.compile(
    r"Nyquist\s+rate\s*:\s*([0-9]+)\s*timesteps?\s*@\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*Hz",
    re.IGNORECASE)

_SPEED_RE = re.compile(r"^Speed:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*MCells/s",
                       re.IGNORECASE | re.MULTILINE)

_ITERATIONS_RE = re.compile(r"Time for\s+(\d+)\s+iterations with\s+(\d+)(?:\.\d*)?\s+cells",
                            re.IGNORECASE)

_DT_LINE_RE = re.compile(r"FDTD timestep is:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*s\b",
                         re.IGNORECASE)

def _solver_run_summary(log_text: str, wall_s: float) -> dict:
    """dt, steps, the last box energy openEMS printed, and its speed."""
    out: dict = {"wall_time_s": round(float(wall_s), 1)}
    d = _DT_LINE_RE.search(log_text)
    if d and float(d.group(1)) > 0.0:
        out.update({"dt_s": float(d.group(1)), "dt_s_uncertainty_rel": 0.0,
                    "dt_s_source": "openEMS's own 'FDTD timestep is:' line"})
    m = _NYQUIST_RE.search(log_text)
    if m:
        n, f = int(m.group(1)), float(m.group(2))
        out.update({"nyquist_steps": n, "nyquist_f_hz": f})
        if "dt_s" not in out:
            # The pinned image prints the timestep line as "0.00 s" (the Sheen
            
            out.update({"dt_s": 1.0 / (2.0 * f * n), "dt_s_uncertainty_rel": 1.0 / n,
                        "dt_s_source": "dt = 1 / (2 f N) from openEMS's Nyquist line"})
    trace = []
    for line in log_text.splitlines():
        p = _PROGRESS_LINE_RE.search(line)
        if p:
            try:
                db = float(p.group(2).replace(" ", ""))
            except ValueError:
                continue
            if np.isfinite(db):
                trace.append([int(p.group(1)), db])
    out["energy_db_trace"] = trace
    out["final_energy_db"] = trace[-1][1] if trace else None
    it = _ITERATIONS_RE.search(log_text)
    if it:
        out["timesteps"] = int(it.group(1))
        out["cells_reported_by_solver"] = int(it.group(2))
    else:
        out["timesteps"] = _gate._timesteps_executed(log_text)
    sp = _SPEED_RE.search(log_text)
    out["speed_mcells_per_s"] = float(sp.group(1)) if sp else None
    if out.get("dt_s") and out.get("timesteps"):
        out["record_length_s"] = out["dt_s"] * out["timesteps"]
    return out

def _realized_geometry(lines_mm, *, patch_x_mm, patch_y_mm, feed_xy_mm, ground_x_mm,
                       ground_y_mm, sub_h_mm, thirds_res_mm, boundary_cells) -> dict:
    if lines_mm is None:
        return {"error": "CSXCAD did not return its grid lines"}
    x, y, z = (np.asarray(lines_mm[a], dtype=float) for a in ("x", "y", "z"))
    out: dict = {"smallest_cell": {a: _smallest_cell(v) for a, v in (("x", x), ("y", y), ("z", z))}}
    edges = {}
    for name, lines, v in (("patch_x_lo", x, patch_x_mm[0]), ("patch_x_hi", x, patch_x_mm[1]),
                           ("patch_y_lo", y, patch_y_mm[0]), ("patch_y_hi", y, patch_y_mm[1])):
        near, snap = _gate.nearest_line(lines, v)
        edges[name] = {"declared_mm": v, "nearest_line_mm": near, "distance_mm": snap}
    out["patch_edges"] = edges
    mer = np.array([-1.0, 2.0]) / 3.0 * thirds_res_mm
    out["thirds_rule_lines"] = {
        "offsets_mm": [float(v) for v in mer],
        "x_declared_mm": [float(v) for v in _thirds(patch_x_mm[0], patch_x_mm[1], thirds_res_mm)],
        "y_declared_mm": [float(v) for v in _thirds(patch_y_mm[0], patch_y_mm[1], thirds_res_mm)],
    }
    fx, fsx = _gate.nearest_line(x, feed_xy_mm[0])
    fy, fsy = _gate.nearest_line(y, feed_xy_mm[1])
    out["feed"] = {"declared_xy_mm": list(feed_xy_mm), "nearest_x_mm": fx, "dx_mm": fsx,
                   "nearest_y_mm": fy, "dy_mm": fsy}
    g0, s0 = _gate.nearest_line(z, 0.0)
    gh, sh = _gate.nearest_line(z, sub_h_mm)
    out["stack"] = {"ground_z_nearest_mm": g0, "ground_z_distance_mm": s0,
                    "patch_z_nearest_mm": gh, "patch_z_distance_mm": sh,
                    "substrate_z_cells": int(np.sum((z >= -1e-9) & (z <= sub_h_mm + 1e-9)) - 1)}
    if boundary_cells:
        faces = {}
        for a, v, span in (("x", x, ground_x_mm), ("y", y, ground_y_mm), ("z", z, (0.0, sub_h_mm))):
            if v.size > 2 * boundary_cells + 1:
                lo_f, hi_f = float(v[boundary_cells]), float(v[-1 - boundary_cells])
                faces[a] = {"inner_face_lo_mm": lo_f, "inner_face_hi_mm": hi_f,
                            "depth_lo_mm": lo_f - float(v[0]), "depth_hi_mm": float(v[-1]) - hi_f,
                            "clearance_to_board_lo_mm": span[0] - lo_f,
                            "clearance_to_board_hi_mm": hi_f - span[1]}
        out["pml"] = {"cells": boundary_cells, "faces": faces}
    return out

def _nf2ff_dump_bytes(sim_dir: str) -> int:
    total = 0
    for name in os.listdir(sim_dir) if os.path.isdir(sim_dir) else []:
        if name.startswith("nf2ff"):
            total += os.path.getsize(os.path.join(sim_dir, name))
    return total

def _farfield(nf2ff, sim_dir: str, f_hz, theta_spec, phi, center, *, drop_dumps: bool) -> dict:
    """One CalcNF2FF call, reported. A failure is recorded, never raised."""
    theta = np.arange(*theta_spec)
    out = {"f_hz": float(f_hz), "theta_deg": list(theta_spec), "phi_deg": list(phi),
           "center_mm": list(center),
           "box_mm": {"start": [float(v) for v in np.asarray(nf2ff.start)],
                      "stop": [float(v) for v in np.asarray(nf2ff.stop)]}}
    t0 = time.time()
    try:
        res = nf2ff.CalcNF2FF(sim_dir, f_hz, theta, list(phi), center=list(center))
        dmax_lin = float(np.asarray(res.Dmax).ravel()[0])
        out["dmax_linear"] = dmax_lin
        out["dmax_dbi"] = float(10.0 * np.log10(dmax_lin))
    except Exception as exc:
        out["error"] = repr(exc)
    out["calc_wall_time_s"] = round(time.time() - t0, 1)
    out["dump_bytes"] = _nf2ff_dump_bytes(sim_dir)
    if drop_dumps:
        for name in os.listdir(sim_dir):
            if name.startswith("nf2ff") and name.endswith(".h5"):
                try:
                    os.remove(os.path.join(sim_dir, name))
                except OSError:
                    pass
        out["dumps_deleted_after"] = True
    return out

def _realized_lines_mm(fdtd):
    """The lines CSXCAD built, per axis, in the CSX unit (mm for both stages)."""
    lines = _gate._mesh_lines(fdtd)
    if lines is None:
        raise RuntimeError("CSXCAD did not return its grid lines; the realized-line check "
                           "cannot run, so the stage is not solved")
    return {ax: np.asarray(lines[ax], dtype=float) for ax in _AXIS_NAMES}

def _require_lines(label: str, lines_mm: dict, line_spec: dict) -> dict:
    check = _line_check(lines_mm, line_spec)
    if not check["passed"]:
        raise RuntimeError(
            f"[{label}] REALIZED-LINE CHECK FAILED before the solve: "
            + "; ".join(check["failures"]))
    return check

def _run_one_port_stage(*, label: str, sim_root: str, threads: int, build, freqs_hz,
                        witness_band_hz, real_nrts, real_end_criteria, realized_fn,
                        line_spec: dict, meta_extra: dict, features_fn, farfield_fn=None,
                        smoke_nrts: int = SMOKE_NRTS,
                        smoke_end_criteria: float = SMOKE_END_CRITERIA):
    ContinuousStructure, openEMS, _unused_msl = _gate._import_openems()
    sim_dir = os.path.join(sim_root, label)
    smoke_dir = os.path.join(sim_root, label + "_smoke")
    record: dict = {}
    meta: dict = {"stage": label}
    meta.update(meta_extra)
    meta["stop_criteria_passed"] = {
        "real": {"NrTS": real_nrts, "EndCriteria": real_end_criteria},
        "smoke": {"NrTS": smoke_nrts, "EndCriteria": smoke_end_criteria},
        "note": "the values handed to openEMS(...) on each pass; none is left to a default",
    }

    try:
        smoke, _p, _n = build(ContinuousStructure, openEMS, nrts=smoke_nrts,
                              end_criteria=smoke_end_criteria)
        meta["line_check_smoke"] = _require_lines(label + "_smoke",
                                                  _realized_lines_mm(smoke), line_spec)
        smoke_log = _gate._run_openems_capturing_stdout(smoke, smoke_dir, threads=threads)
        _gate._scan_stdout_for_bad_patterns(smoke_log, label + "_smoke")

        fdtd, port, nf2ff = build(ContinuousStructure, openEMS, nrts=real_nrts,
                                  end_criteria=real_end_criteria)
        realized_mm = _realized_lines_mm(fdtd)
        meta["line_check"] = _require_lines(label, realized_mm, line_spec)
        meta["edge_table_realized"] = _edge_table(realized_mm, line_spec)
        meta["mesh_summary_realized"] = _mesh_summary(realized_mm, 1e-3)
        lines = _gate._mesh_lines(fdtd)
        lines_um = _gate.lines_in_um(lines, 1e-3)
        meta["mesh_realized"] = _gate._mesh_realized(
            lines_um, substrate_thickness_um=meta_extra["substrate_thickness_um"])
        meta["geometry_realized"] = realized_fn(lines)

        t0 = time.time()
        real_log = _gate._run_openems_capturing_stdout(fdtd, sim_dir, threads=threads)
        meta["solver_run"] = _solver_run_summary(real_log, time.time() - t0)
        meta["stdout_log_path"] = os.path.join(sim_dir, "_openems_stdout.log")
        meta["smoke_stdout_log_path"] = os.path.join(smoke_dir, "_openems_stdout.log")
        _gate._scan_stdout_for_bad_patterns(real_log, label, check_truncation=True)

        freqs = np.asarray(freqs_hz, dtype=float)
        port.CalcPort(sim_dir, freqs)
        inc_peak, n_samples = _gate._check_excitation_and_trace(port, sim_dir, label)
        meta["excitation_energy_peak"] = inc_peak
        meta["port_trace_samples"] = n_samples
        if _gate._log_indicates_truncation(real_log):
            raise RuntimeError(
                f"[{label}] SANITY GATE 'end criteria reached' FAILED: openEMS's own "
                f"'reached before the end-criteria of' warning is in this real pass's "
                f"captured log -- the run hit its NrTS cap before the field decayed, so "
                f"the spectrum is truncated and no record is written.")

        uf_inc = np.asarray(port.uf_inc, dtype=np.complex128)
        s11 = np.asarray(port.uf_ref, dtype=np.complex128) / uf_inc
        zin = np.asarray(port.uf_tot, dtype=np.complex128) / np.asarray(port.if_tot, dtype=np.complex128)
        power = np.abs(s11) ** 2
        band = (freqs >= witness_band_hz[0]) & (freqs <= witness_band_hz[1])
        record.update({
            "freqs_ghz": (freqs / 1e9).tolist(),
            "s11_re": s11.real.tolist(),
            "s11_im": s11.imag.tolist(),
            "s11_mag": np.abs(s11).tolist(),
            "s11_deg": np.degrees(np.angle(s11)).tolist(),
            "zin_re_ohm": zin.real.tolist(),
            "zin_im_ohm": zin.imag.tolist(),
            "s11_power": power.tolist(),
            "max_s11_power_band": float(np.max(power[band])),
            "min_s11_power_band": float(np.min(power[band])),
            "witness_band_ghz": [witness_band_hz[0] / 1e9, witness_band_hz[1] / 1e9],
            "passivity_tol": 1.0 + PASSIVITY_TOL,
            "z_ref_ohm": float(np.real(np.asarray(port.Z_ref))) if np.ndim(port.Z_ref) == 0 else None,
        })
        print(f"  |S11|^2 over {witness_band_hz[0]/1e9:.2f}-{witness_band_hz[1]/1e9:.2f} GHz: "
              f"max {record['max_s11_power_band']:.4f}, min {record['min_s11_power_band']:.4f} "
              f"(tol {1.0 + PASSIVITY_TOL:.2f})", flush=True)
        meta["openems"] = _gate._openems_version(real_log)
        record.update(features_fn(freqs, s11, zin))
        _gate._non_physical_guard(np.abs(s11), label + "_s11")
        # The shared witness, untouched, fed zeros for S21: it bounds |S11|^2.
        _gate._passivity_witness(s11, np.zeros_like(s11), label,
                                 tol=PASSIVITY_TOL, idx=band)
    except RuntimeError as exc:
        raise _gate.StageFailure(str(exc), stage=label, partial=record, meta=meta) from exc

    if farfield_fn is not None and nf2ff is not None:
        record["farfield"] = farfield_fn(nf2ff, sim_dir, record)
    meta["end_criteria_reached"] = True
    return record, meta

def _run_stage_a(*, sim_root: str, threads: int, sf) -> tuple:
    def build(ContinuousStructure, openEMS, *, nrts, end_criteria):
        return _build_stage_a_tutorial(ContinuousStructure, openEMS, nrts=nrts,
                                       end_criteria=end_criteria)

    def realized(lines):
        mesh_res = C0 / (A_F0_HZ + A_FC_HZ) / 1e-3 / 20
        return _realized_geometry(lines, patch_x_mm=(-16.0, 16.0), patch_y_mm=(-20.0, 20.0),
                                  feed_xy_mm=(-6.0, 0.0), ground_x_mm=(-30.0, 30.0),
                                  ground_y_mm=(-30.0, 30.0), sub_h_mm=1.524,
                                  thirds_res_mm=mesh_res / 2, boundary_cells=0)

    def farfield(nf2ff, sim_dir, record):
        pick = record.get("tutorial_pick") or {}
        if pick.get("f_hz") is None:
            return {"skipped": "the tutorial's own pick found no resonance, so the "
                               "tutorial computes no far field"}
        return _farfield(nf2ff, sim_dir, pick["f_hz"], A_FARFIELD_THETA, A_FARFIELD_PHI,
                         A_FARFIELD_CENTER, drop_dumps=True)

    return _run_one_port_stage(
        label="stage_a", sim_root=sim_root, threads=threads, build=build,
        freqs_hz=stage_a_freqs_hz(), witness_band_hz=STAGE_A_BAND_HZ,
        real_nrts=A_REAL_NRTS, real_end_criteria=A_REAL_END_CRITERIA,
        realized_fn=realized, line_spec=_line_spec_a(),
        meta_extra={
            "model": "openEMS python/Tutorials/Simple_Patch_Antenna.py, verbatim -- the "
                     "reproduce gate, NOT this case's board",
            "substrate_thickness_um": 1524.0,
            "nrts_declared": A_REAL_NRTS,
            "end_criteria_declared": A_REAL_END_CRITERIA,
            "boundary": ["MUR"] * 6,
            "calcport_grid": f"linspace({STAGE_A_BAND_HZ[0]:g}, {STAGE_A_BAND_HZ[1]:g}, {A_N_FREQS})",
            "plan_estimate": _plan_for_record(_plan_a()),
        },
        features_fn=_one_port_features(sf, STAGE_A_BAND_HZ, with_tutorial_pick=True),
        farfield_fn=farfield)
