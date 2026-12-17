"""Hand-computed ladder and comparison cases."""

import itertools
import math
import unittest
import rules as r


def row(n, e, cannot=False, match=True):
    return dict(
        n=n,
        P_cannot_judge=cannot,
        P_counts_match=match,
        **{"e_" + q: e for q in ("S64", "J", "F", "P", "Pprime")},
    )


def time(n, censor="none"):
    return dict(n=None if censor == "above" else n, bound_n=n, censor=censor)


def exact(value):
    return dict(value=value, low=value, high=value, bound="exact")


def interval(low, high):
    return dict(low=low, high=high)


def case(value=0.0, **changes):
    result = dict(reference_ok=True, counts=True, P1_c=True, L=exact(value))
    result.update(changes)
    return result


class LadderTests(unittest.TestCase):
    def test_distinct_ceil_rows(self):

        self.assertEqual(r.geometric_rows(40, 45), [40, 41, 43, 44, 45])

        self.assertEqual(r.geometric_rows(1, 3), [1, 2, 3])

    def test_t1_all_five_and_refusals(self):
        calls = []

        def complete(n, index):
            calls.append((n, index))
            if (n, index) in [(5, 4), (6, 1)]:
                raise r.CompletionRefused("source on")

        result = r.ladder(2.1, 1e-9, 20, complete)
        self.assertEqual(result["T_1"], 7)
        self.assertEqual(result["T_max"], 10)
        self.assertEqual(result["rows"], [7, 8, 9, 10])
        self.assertEqual([x["n"] for x in result["refusals"]], [5, 6])
        self.assertEqual([x["failures"][0]["record"] for x in result["refusals"]], [4, 1])
        self.assertEqual(
            calls,
            [
                (5, 0),
                (5, 1),
                (5, 2),
                (5, 3),
                (5, 4),
                (6, 0),
                (6, 1),
                (6, 2),
                (6, 3),
                (6, 4),
                (7, 0),
                (7, 1),
                (7, 2),
                (7, 3),
                (7, 4),
            ],
        )

    def test_cap_and_no_accepted_row(self):
        self.assertEqual(r.ladder(2, 1e-9, 100, lambda n, i: None)["T_max"], 30)
        self.assertEqual(r.ladder(2, 1e-9, 19, lambda n, i: None)["T_max"], 9)

        def refuse(n, i):
            raise r.CompletionRefused("source on")

        with self.assertRaises(r.CompletionRefused):
            r.ladder(2, 1e-9, 10, refuse)

        def bug(n, i):
            raise RuntimeError("not a completion refusal")

        with self.assertRaises(RuntimeError):
            r.ladder(2, 1e-9, 10, bug)

    def test_refusal_fails_every_suffix(self):
        refused = r.refusal_row(30, "source on")
        for q in ("S64", "J", "F", "P", "Pprime"):
            self.assertEqual(refused["e_" + q], math.inf)
            self.assertEqual(
                r.shortest([10, 20, 30, 40], [0.001, 0.001, refused["e_" + q], 0.001], 45),
                dict(n=40, bound_n=40, censor="none"),
            )

    def test_suffix_and_below(self):
        self.assertEqual(
            r.shortest([10, 20, 30, 40], [0.001, 0.02, 0.01, 0.001], 45),
            dict(n=30, bound_n=30, censor="none"),
        )
        self.assertEqual(
            r.shortest([10, 20, 30], [0.01, 0.001, 0.01], 35), dict(n=10, bound_n=10, censor="below")
        )

    def test_suffix_above_nonfinite_and_cap(self):
        for error in (0.011, math.nan, math.inf):
            self.assertEqual(
                r.shortest([10, 20, 30], [0.001, 0.001, error], 35),
                dict(n=None, bound_n=35, censor="above"),
            )
        self.assertEqual(
            r.shortest([10, 20, 30], [math.nan, 0.01, 0.001], 35), dict(n=20, bound_n=20, censor="none")
        )


class IsolationTests(unittest.TestCase):
    def test_plain_and_two_percent(self):
        self.assertEqual(r.isolated_rows([row(10, 0.001), row(20, 0.012), row(30, 0.001)]), [1])
        self.assertEqual(r.isolated_rows([row(10, 0.001), row(20, 0.02), row(30, 0.01)]), [1])

    def test_edge_rows(self):
        self.assertEqual(r.isolated_rows([row(10, 0.012), row(20, 0.001), row(30, 0.012)]), [])
        self.assertEqual(r.isolated_rows([row(10, 0.012)]), [])
        self.assertEqual(r.isolated_rows([row(10, 0.012), row(20, 0.001)]), [])

    def test_adjacent_and_thresholds(self):
        self.assertEqual(
            r.isolated_rows([row(10, 0.001), row(20, 0.012), row(30, 0.012), row(40, 0.001)]), []
        )
        self.assertEqual(r.isolated_rows([row(10, 0.001), row(20, 0.01), row(30, 0.001)]), [])
        self.assertEqual(r.isolated_rows([row(10, 0.001), row(20, 0.020001), row(30, 0.001)]), [])

    def test_excluded_failure_paths(self):
        for bad in (
            row(20, math.nan),
            row(20, math.inf),
            row(20, 0.012, cannot=True),
            row(20, 0.012, match=False),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(r.isolated_rows([row(10, 0.001), bad, row(30, 0.001)]), [])

    def test_primary_and_isolated_metrics(self):
        rows = [row(10, 0.001), row(20, 0.012), row(30, 0.001), row(40, 0.001)]
        m = r.metrics(rows, 10, 45)
        self.assertEqual(m["T_c"]["P"], dict(n=30, bound_n=30, censor="none"))
        self.assertEqual(m["T_c_P_iso"], dict(n=10, bound_n=10, censor="below"))
        self.assertEqual(m["isolated_rows"], [dict(n=20, e_P=0.012)])
        self.assertAlmostEqual(m["L"]["value"], 0.0)
        self.assertAlmostEqual(m["L_iso"]["value"], -1.0986122886681098)
        self.assertEqual(rows[1]["e_P"], 0.012)

    def test_p1c(self):
        rows = [row(10, 0.02, cannot=True), row(20, 0.001)]
        self.assertEqual(r.p1c(rows, time(20)), dict(passed=False, last_failure_n=10))
        rows[0] = row(10, 0.02, match=False)
        self.assertFalse(r.p1c(rows, time(20))["passed"])
        rows[0] = row(10, 0.02)
        self.assertTrue(r.p1c(rows, time(20))["passed"])
        self.assertEqual(r.p1c(rows, time(10, "below")), dict(passed=True, last_failure_n=None))
        rows[-1] = row(20, 0.02, cannot=True)
        self.assertEqual(r.p1c(rows, time(25, "above")), dict(passed=False, last_failure_n=20))


class BoundTests(unittest.TestCase):
    def test_four_above_censor_combinations(self):

        for cp, cs, kind, low, high in [
            ("none", "none", "exact", 0.6931471805599453, 0.6931471805599453),
            ("above", "none", "lower", 0.6931471805599453, math.inf),
            ("none", "above", "upper", -math.inf, 0.6931471805599453),
            ("above", "above", "unbounded", -math.inf, math.inf),
        ]:
            with self.subTest(cp=cp, cs=cs):
                a = r.log_ratio(time(400, cp), time(200, cs), 100)
                self.assertEqual(a["bound"], kind)
                self.assertAlmostEqual(a["value"], 0.6931471805599453)
                self.assertEqual(a["low"], low)
                self.assertEqual(a["high"], high)

    def test_below_clamps_to_t1_and_negative_l(self):
        self.assertAlmostEqual(
            r.log_ratio(time(50, "below"), time(200), 100)["value"], -0.6931471805599453
        )
        self.assertAlmostEqual(
            r.log_ratio(time(200), time(50, "below"), 100)["value"], 0.6931471805599453
        )
        self.assertEqual(r.log_ratio(time(50, "below"), time(70, "below"), 100)["value"], 0.0)

    def test_open_bounds_at_rule_threshold(self):

        c0 = case(L=r.log_ratio(time(120, "above"), time(100), 100))
        self.assertIs(r.evaluate({"C0": c0})["R1"], True)

        c0 = case(L=r.log_ratio(time(120), time(100, "above"), 10))
        self.assertIs(r.evaluate({"C0": c0})["R1"], False)


class RuleTests(unittest.TestCase):
    def test_r1_and_eligibility(self):
        self.assertIs(r.evaluate({"C0": case(0.2)})["R1"], True)
        self.assertIs(r.evaluate({"C0": case(r.TAU)})["R1"], False)
        self.assertIs(r.evaluate({"C0": case(-0.1)})["R1"], False)
        self.assertIsNone(r.evaluate({})["R1"])
        for key in ("reference_ok", "counts", "P1_c"):
            self.assertIsNone(r.evaluate({"C0": case(0.3, **{key: False})})["R1"])

    def test_r2_zero_one_two_judged(self):
        self.assertIsNone(r.evaluate({"C0": case(0.0)})["R2"])
        self.assertIsNone(r.evaluate({"C0": case(0.0), "bii-1": case(0.3)})["R2"])
        d = r.evaluate({"C0": case(0.0), "bii-1": case(0.3), "bii-2": case(0.4)})
        self.assertIs(d["R2"], True)
        self.assertEqual(d["R2_judged"], ["bii-1", "bii-2"])
        d = r.evaluate({"C0": case(0.0), "bii-1": case(0.3), "bii-2": case(0.4, P1_c=False)})
        self.assertIsNone(d["R2"])

    def test_r2_false_inclusive_bar_and_margins(self):
        self.assertIs(r.evaluate({"C0": case(0.0), "bii-1": case(0.3), "bii-2": case(0.1)})["R2"], False)
        self.assertIs(r.evaluate({"C0": case(0.2), "bii-1": case(0.5), "bii-2": case(0.6)})["R2"], False)
        d = r.evaluate({"C0": case(0.0), "bii-1": case(r.TAU), "bii-2": case(2 * r.TAU)})
        self.assertIs(d["R2"], True)
        self.assertAlmostEqual(d["R2_cases"]["bii-1"]["margin_tau"]["low"], 0.0)
        self.assertAlmostEqual(d["R2_cases"]["bii-2"]["margin_tau"]["low"], 1.0)

    def test_stored_threshold(self):

        close = {"bii-1": case(0.341), "bii-2": case(0.536), "bii-3": case(0.244)}
        self.assertAlmostEqual(0.244 - r.TAU, 0.0616784432060454, places=14)
        self.assertIs(r.evaluate(dict(close, C0=case(0.0616)))["R2"], True)
        self.assertIs(r.evaluate(dict(close, C0=case(0.0617)))["R2"], False)

    def test_judged_for_one_step_only(self):
        b2 = case(L=interval(0.1, 0.3))
        d = r.evaluate({"C0": case(0.0), "bii-1": case(0.4), "bii-2": b2, "C1": case(-0.2)})
        self.assertFalse(d["R2_cases"]["bii-2"]["judged"])
        self.assertTrue(d["R3_main"]["judged"])
        self.assertIs(d["R3"], True)
        c0 = case(L=interval(0.1, math.inf))
        d = r.evaluate({"C0": c0, "bii-1": case(0.8), "bii-2": case(0.9)})
        self.assertIsNone(d["R1"])
        self.assertIsNone(d["R2_control"]["value"])
        self.assertIsNone(d["R2_cases"]["bii-1"]["value"])

    def test_r3_main_and_missing(self):
        self.assertIsNone(r.evaluate({})["R3"])
        self.assertIsNone(r.evaluate({"C1": case(0.0)})["R3"])
        self.assertIs(r.evaluate({"C1": case(0.0), "bii-2": case(0.3)})["R3"], True)
        self.assertIs(r.evaluate({"C1": case(0.0), "bii-2": case(r.TAU)})["R3"], False)
        self.assertIsNone(r.evaluate({"C1": case(0.0), "bii-2": case(L=interval(0.1, 0.3))})["R3"])
        self.assertIsNone(r.evaluate({"C1": case(0.0, counts=False), "bii-2": case(0.3)})["R3"])

    def test_r3_optional_c2(self):
        c = {"C1": case(0.2), "bii-2": case(0.6)}
        self.assertIs(r.evaluate(dict(c, C2=case(0.3)))["R3"], True)
        self.assertIs(r.evaluate(dict(c, C2=case(0.0)))["R3"], False)
        self.assertIs(r.evaluate(dict(c, C2=case(0.8)))["R3"], False)
        self.assertIs(r.evaluate(dict(c, C2=case(0.8, P1_c=False)))["R3"], True)
        d = r.evaluate(dict(c, C2=case(L=interval(-0.5, 0.8))))
        self.assertFalse(d["R3_C2_judged"])
        self.assertIs(d["R3"], True)

        self.assertIsNone(
            r.evaluate({"C1": case(0.0), "bii-2": case(L=interval(0.1, 0.3)), "C2": case(-1.0)})["R3"]
        )

    def test_both_above_unjudged(self):
        c = case(L=r.log_ratio(time(1000, "above"), time(1000, "above"), 100))
        d = r.evaluate({"C0": c, "bii-1": case(0.4), "bii-2": case(0.5)})
        self.assertIsNone(d["R1"])
        self.assertIsNone(d["R2"])
        self.assertEqual(d["branch"]["number"], 1)

    def test_all_54_branch_inputs(self):

        expected = {
            (True, True): (2, "close"),
            (True, False): (2, "close"),
            (True, None): (2, "close"),
            (False, True): (3, "stage 2"),
            (False, None): (1, "desk"),
            (None, True): (1, "desk"),
            (None, False): (1, "desk"),
            (None, None): (1, "desk"),
        }
        count = 0
        for r1, r2, r3, judged in itertools.product(
            (True, False, None), (True, False, None), (True, False, None), (True, False)
        ):
            count += 1
            result = r.branch(r1, r2, r3, judged)
            if not judged:
                want = (1, "desk")
            elif (r1, r2) == (False, False):
                want = {True: (4, "stage 2"), False: (4, "close"), None: (4, "desk")}[r3]
            else:
                want = expected[(r1, r2)]
            self.assertEqual((result["number"], result["action"]), want)
            self.assertIn(result["number"], (1, 2, 3, 4))
        self.assertEqual(count, 54)

    def test_all_cases_replaced_for_isolated_branch(self):
        c = {"C0": case(0.0), "bii-1": case(0.3), "bii-2": case(0.4)}
        for name in c:
            c[name].update(L_iso=exact(0.2 if name == "C0" else 0.5), P1_c_iso=True)
        d = r.evaluate_readings(c)
        self.assertEqual(d["primary"]["branch"]["number"], 3)
        self.assertEqual(d["isolated"]["branch"]["number"], 2)
        self.assertTrue(d["branch_changed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
