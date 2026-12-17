"""Crossing times, censored ratios and comparisons for the five-record ladder."""

if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).print_help()
    raise SystemExit
from fractions import Fraction
import math

TAU = math.log(1.2)
BAR = 0.01
QUANTITIES = ("S64", "J", "F", "P", "Pprime")
EDGE_ROWS_ISOLATABLE = False
R2_MIN_JUDGED = 2


class CompletionRefused(ValueError):
    """The supplied completion callback's explicit refusal signal."""


def geometric_rows(t1, cap):
    """Distinct ceil(T1 * 1.025**k), without floating-point ceil artifacts."""
    if not isinstance(t1, int) or not isinstance(cap, int) or not 0 < t1 <= cap:
        raise ValueError("require integer 0 < T1 <= cap")
    rows, value = [], Fraction(t1)
    while True:
        n = math.ceil(value)
        if n > cap:
            return rows
        if not rows or rows[-1] != n:
            rows.append(n)
        value *= Fraction(41, 40)


def ladder(t_off_steps, dt, t_long_steps, complete):
    """Search from ceil(2*t_off_steps); complete(n, record_index) for all five.

    Callback success is a return without CompletionRefused. Unexpected errors
    propagate. Refusals below T1 are retained. Cap is the whole-step floor of
    min(30 ns, TL/2); it need not itself be a geometric row.
    """
    if dt <= 0 or t_long_steps <= 0 or t_off_steps < 0:
        raise ValueError("invalid record clock")
    cap = min(math.floor(Fraction("0.000000030") / Fraction(str(dt))), t_long_steps // 2)
    refusals = []
    for n in range(max(1, math.ceil(2 * t_off_steps)), cap + 1):
        failed = []
        for index in range(5):
            try:
                complete(n, index)
            except CompletionRefused as exc:
                failed.append(dict(record=index, reason=str(exc)))
        if not failed:
            return dict(T_1=n, T_max=cap, rows=geometric_rows(n, cap), refusals=refusals)
        refusals.append(dict(n=n, failures=failed))
    raise CompletionRefused("no accepted five-record completion through T_max")


def refusal_row(n, reason):
    """A refusal above T1 fails every quantity, including J and Pprime."""
    return dict(
        n=n,
        refused=True,
        failures=[str(reason)],
        P_cannot_judge=True,
        P_counts_match=False,
        **{"e_" + q: math.inf for q in QUANTITIES},
    )


def shortest(ns, errors, cap):
    """Check B's <= 1e-2 finite suffix, with above censoring at the cap."""
    if not ns or len(ns) != len(errors) or any(a >= b for a, b in zip(ns, ns[1:])) or cap < ns[-1]:
        raise ValueError("require ordered nonempty rows and a cap at/above the last row")
    start = None
    for i in range(len(ns) - 1, -1, -1):
        if not math.isfinite(errors[i]) or errors[i] > BAR:
            break
        start = i
    if start is None:
        return dict(n=None, bound_n=cap, censor="above")
    return dict(n=ns[start], bound_n=ns[start], censor="below" if start == 0 else "none")


def isolated_rows(rows):
    """Indices on the original ladder; eligibility never changes recursively."""

    def passed(row):
        return math.isfinite(row["e_P"]) and row["e_P"] <= BAR

    result = []
    for i, row in enumerate(rows):
        if not EDGE_ROWS_ISOLATABLE and (i == 0 or i == len(rows) - 1):
            continue
        e = row["e_P"]
        if (
            (i == 0 or passed(rows[i - 1]))
            and (i + 1 == len(rows) or passed(rows[i + 1]))
            and math.isfinite(e)
            and BAR < e <= 2 * BAR
            and not row["P_cannot_judge"]
            and row["P_counts_match"]
        ):
            result.append(i)
    return result


def log_ratio(p, s, t1):
    """L and its open bounds; a below-censored time enters as T1."""

    def endpoint(t):
        return t1 if t["censor"] == "below" else max(t["bound_n"], t1)

    value = math.log(endpoint(p) / endpoint(s))
    pa, sa = p["censor"] == "above", s["censor"] == "above"
    if pa and sa:
        return dict(
            value=value, bound="unbounded", low=-math.inf, high=math.inf, low_open=True, high_open=True
        )
    if pa:
        return dict(value=value, bound="lower", low=value, high=math.inf, low_open=True, high_open=True)
    if sa:
        return dict(value=value, bound="upper", low=-math.inf, high=value, low_open=True, high_open=True)
    return dict(value=value, bound="exact", low=value, high=value, low_open=False, high_open=False)


def p1c(rows, tc_p):
    """Check B's last-failure rule, including all-pass and no-suffix cases."""
    before = [r for r in rows if tc_p["n"] is None or r["n"] < tc_p["n"]]
    last = before[-1] if before else None
    return dict(
        passed=last is None or (not last["P_cannot_judge"] and last["P_counts_match"]),
        last_failure_n=None if last is None else last["n"],
    )


def metrics(rows, t1, cap, denominator="S64"):
    """Primary and isolated readings from already computed numerical rows.

    Set aside isolated rows only for P's suffix. Keep the original T1 and cap,
    and reapply P1-c on the retained P rows. No case eligibility is invented.
    """
    ns = [r["n"] for r in rows]
    if not ns or ns[0] != t1:
        raise ValueError("rows must start at T1")
    tc = {q: shortest(ns, [r["e_" + q] for r in rows], cap) for q in QUANTITIES}
    ids = isolated_rows(rows)
    retained = [r for i, r in enumerate(rows) if i not in ids]
    iso_p = shortest([r["n"] for r in retained], [r["e_P"] for r in retained], cap)
    return dict(
        T_c=tc,
        T_c_P_iso=iso_p,
        isolated_rows=[dict(n=rows[i]["n"], e_P=rows[i]["e_P"]) for i in ids],
        L=log_ratio(tc["P"], tc[denominator], t1),
        L_iso=log_ratio(iso_p, tc[denominator], t1),
        P1_c=p1c(rows, tc["P"]),
        P1_c_iso=p1c(retained, iso_p),
    )


def _difference(a, b, offset):
    """Interval of (a - b - offset)/tau: positive means >= has margin."""
    return dict(
        low=(a["low"] - b["high"] - offset) / TAU,
        high=(a["high"] - b["low"] - offset) / TAU,
        low_open=a.get("low_open", False) or b.get("high_open", False),
        high_open=a.get("high_open", False) or b.get("low_open", False),
    )


def _step(a, b, offset=0.0, strict=False):
    m = _difference(a, b, offset)
    lo, hi = m["low"], m["high"]
    if strict:
        value = True if lo > 0 or (lo == 0 and m["low_open"]) else False if hi <= 0 else None
    else:
        value = True if lo >= 0 else False if hi < 0 or (hi == 0 and m["high_open"]) else None
    return dict(value=value, judged=value is not None, margin_tau=m)


def _usable(case):
    return bool(case and case.get("reference_ok") and case.get("counts") and case.get("P1_c"))


def _and(values):

    if None in values:
        return None
    return all(values)


def branch(r1, r2, r3, c0_judged):
    """A single §5 branch. An unresolved R2 cannot establish 'not R2'."""
    if not c0_judged or r1 is None:
        return dict(number=1, action="desk", reason="C0 not judged for R1")
    if r1:
        return dict(number=2, action="close", reason="R1")
    if r2 is None:
        return dict(number=1, action="desk", reason="R2 not formed")
    if r2:
        return dict(number=3, action="stage 2", reason="R2")
    return dict(
        number=4,
        action="desk" if r3 is None else "stage 2" if r3 else "close",
        reason="C1 and C2 needed or R3 unjudged" if r3 is None else "R3",
    )


def evaluate(cases):
    """Mapping names -> {reference_ok, counts, P1_c, L: interval}.

    Each
    inequality records its own judgment. C2 enters R3 only when both of its
    optional comparisons are judged; otherwise its unjudged status is reported.
    """
    missing = dict(value=None, judged=False, margin_tau=None)
    zero = dict(low=0.0, high=0.0)
    c0 = cases.get("C0")
    usable0 = _usable(c0)
    r1_step = _step(c0["L"], zero, TAU, strict=True) if usable0 else missing.copy()
    control = _step(zero, c0["L"], -TAU) if usable0 else missing.copy()
    steps = {}
    for name in ("bii-1", "bii-2", "bii-3"):
        case = cases.get(name)
        steps[name] = _step(case["L"], c0["L"], TAU) if usable0 and _usable(case) else missing.copy()
    judged = [k for k, v in steps.items() if v["judged"]]
    r2 = (
        _and([control["value"]] + [steps[k]["value"] for k in judged])
        if len(judged) >= R2_MIN_JUDGED
        else None
    )
    c1, c2, b2 = cases.get("C1"), cases.get("C2"), cases.get("bii-2")
    main = _step(b2["L"], c1["L"], TAU, strict=True) if _usable(c1) and _usable(b2) else missing.copy()
    c2_steps = {}
    if _usable(c1) and _usable(b2) and _usable(c2):
        c2_steps = dict(
            C1_le_C2_plus_tau=_step(c2["L"], c1["L"], -TAU),
            C2_le_B2_plus_tau=_step(b2["L"], c2["L"], -TAU),
        )
    c2_judged = bool(c2_steps) and all(s["judged"] for s in c2_steps.values())
    r3 = _and([main["value"]] + ([s["value"] for s in c2_steps.values()] if c2_judged else []))
    r1 = r1_step["value"]
    return dict(
        R1=r1,
        R2=r2,
        R3=r3,
        R1_step=r1_step,
        R2_control=control,
        R2_cases=steps,
        R2_judged=judged,
        R3_main=main,
        R3_C2=c2_steps,
        R3_C2_judged=c2_judged,
        branch=branch(r1, r2, r3, r1_step["judged"]),
    )


def evaluate_readings(cases):
    """Evaluate all run cases together with primary L and then with L_iso."""
    primary = evaluate(cases)
    isolated = evaluate(
        {name: dict(case, L=case["L_iso"], P1_c=case["P1_c_iso"]) for name, case in cases.items()}
    )
    return dict(
        primary=primary, isolated=isolated, branch_changed=primary["branch"] != isolated["branch"]
    )
