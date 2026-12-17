"""Read the control and spacing cases or evaluate their comparison rules."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("C0", "bii-1", "bii-2", "bii-3"))
    parser.add_argument("--rules", action="store_true")
    args = parser.parse_args()

    if bool(args.case) == args.rules:
        parser.error("select one case or --rules")
import json
import os
from pathlib import Path
import time

import read_ladder as reader
import rules

OUT = Path("runs/boxes/readings")
NAMES = ("C0", "bii-1", "bii-2", "bii-3")
EXPECTED = {"C0": 2498, "bii-1": 2526, "bii-2": 2532, "bii-3": 2522}


def dump(path, value):
    path.write_text(json.dumps(reader.rc.poles.safe(value), indent=2, allow_nan=False) + "\n")


def case_run(name):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus[:4])
    start = time.monotonic()
    case = reader.load_case(name)
    ladder = reader.ladder(case)
    assert ladder["T_1"] == EXPECTED[name] and len(ladder["rows"]) == 103 and ladder["T_max"] == 31470
    result = reader.read_case(case, ladder["rows"], cap=ladder["T_max"])
    result["ladder"] = ladder
    result["metrics"] = rules.metrics(result["rows"], ladder["T_1"], ladder["T_max"])
    result["metrics_J"] = rules.metrics(result["rows"], ladder["T_1"], ladder["T_max"], denominator="J")
    result["elapsed_s"] = time.monotonic() - start
    dump(OUT / (name + ".json"), result)
    print("DONE", name, result["elapsed_s"], flush=True)


def rule_run():
    cases = {}
    for name in NAMES:
        data = json.loads((OUT / (name + ".json")).read_text())

        def restore(x):
            if isinstance(x, dict):
                return {k: restore(v) for k, v in x.items()}
            if isinstance(x, list):
                return [restore(v) for v in x]
            if x in ("inf", "-inf", "nan"):
                return float(x)
            return x

        data = restore(data)
        m = data["metrics"]

        cases[name] = dict(
            reference_ok=True,
            counts=True,
            P1_c=m["P1_c"]["passed"],
            P1_c_iso=m["P1_c_iso"]["passed"],
            L=m["L"],
            L_iso=m["L_iso"],
        )
    result = rules.evaluate_readings(cases)
    j_cases = {}
    for name in NAMES:
        data = restore(json.loads((OUT / (name + ".json")).read_text()))
        m = data["metrics_J"]
        j_cases[name] = dict(
            reference_ok=True,
            counts=True,
            P1_c=m["P1_c"]["passed"],
            P1_c_iso=m["P1_c_iso"]["passed"],
            L=m["L"],
            L_iso=m["L_iso"],
        )
    result["J_denominator"] = rules.evaluate_readings(j_cases)
    result["case_inputs"] = cases
    dump(OUT / "control-rules.json", result)
    print("RULES", json.dumps(reader.rc.poles.safe(result)), flush=True)


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    reader.rc.scene.check_revision()
    if args.case:
        case_run(args.case)
    else:
        rule_run()


if __name__ == "__main__":
    main(args)
