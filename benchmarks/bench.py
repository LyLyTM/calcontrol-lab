"""Benchmark tables for calcontrol-lab (exact Fractions, printed decimal)."""
from fractions import Fraction as F

from calcontrol.core import (
    calendar_groups, census_calendar_vs_state, drift_scales,
    evaluate_grouping_expected, evaluate_noisy_state, flat_groups,
    noisy_state_groups, optimal_q, phase_dists, profile_stability,
    score_dist, selection_bias_census, winkler, coverage,
)


def d(x, nd=4):
    return f"{float(x):.{nd}f}"


def table1_census():
    print("== 1. Census: calendar vs matched-count state partitions "
          "(60 profiles, H=6, K=3, 90 partitions) ==")
    s = census_calendar_vs_state()
    print(f"calendar beats flat {s['cal_beats_flat']}/60, beats median "
          f"state partition {s['cal_beats_median_state']}/60, beats best "
          f"state partition {s['cal_beats_best_state']}/60")
    print(f"mean Winkler flat {d(s['flat_wink'])} calendar "
          f"{d(s['cal_wink'])} best partition {d(s['best_wink'])}; "
          f"mean calendar rank {d(s['cal_rank_sum'], 1)}/90")


def table2_heterogeneity():
    print("\n== 2. Phase heterogeneity (scales r^h, n=40/phase, expected) ==")
    print("r      flat cov/wink/worst   cal2 cov/wink/worst   "
          "cal4 cov/wink/worst")
    for r in [F(1), F(5, 4), F(3, 2), F(2), F(4)]:
        dists = phase_dists([r ** h for h in range(4)])
        cells = []
        for g in [flat_groups(4), calendar_groups(4, 2),
                  calendar_groups(4, 4)]:
            cov, w, covs, _ = evaluate_grouping_expected(dists, dists, g, 40)
            cells.append(f"{d(cov,3)}/{d(w,3)}/{d(min(covs),3)}")
        print(f"{d(r,2):6} " + "   ".join(cells))


def table3_finite_n():
    print("\n== 3. Finite calibration: splitting cost (scales 1,1,2,2) ==")
    print("n/phase  flat cov/wink   cal2 cov/wink   cal4 cov/wink")
    dists = phase_dists([F(1), F(1), F(2), F(2)])
    for n in [3, 5, 9, 10, 20, 40, 100]:
        cells = []
        for g in [flat_groups(4), calendar_groups(4, 2),
                  calendar_groups(4, 4)]:
            cov, w, _, _ = evaluate_grouping_expected(dists, dists, g, n)
            cells.append(f"{d(cov,3)}/{d(w,3)}")
        print(f"{n:7}  " + "   ".join(cells))


def table4_drift():
    print("\n== 4. Profile drift calibration->test (scales 1,2,4,8) ==")
    print("lambda stability  flat cov/wink   cal2 cov/wink   cal4 cov/wink")
    scales = [F(1), F(2), F(4), F(8)]
    cd = phase_dists(scales)
    for lam in [F(0), F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(1)]:
        test = phase_dists(drift_scales(scales, lam))
        cells = []
        for g in [flat_groups(4), calendar_groups(4, 2),
                  calendar_groups(4, 4)]:
            cov, w, _, _ = evaluate_grouping_expected(cd, test, g, 40)
            cells.append(f"{d(cov,3)}/{d(w,2)}")
        stab = profile_stability(scales, drift_scales(scales, lam))
        print(f"{d(lam,3):6} {d(stab,3):9}  " + "   ".join(cells))


def table5_noisy_state():
    print("\n== 5. Learned-state label noise (scales 1,1,4,4, K=2) ==")
    dists = phase_dists([F(1), F(1), F(4), F(4)])
    cov, w, _, _ = evaluate_grouping_expected(
        dists, dists, calendar_groups(4, 2), 40)
    print(f"calendar bins: cov {d(cov,3)} wink {d(w,3)}")
    for eps in [F(0), F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
        P = noisy_state_groups(4, 2, eps)
        cov, w, qs = evaluate_noisy_state(dists, dists, P, 80)
        print(f"eps {d(eps,2)}: cov {d(cov,3)} wink {d(w,3)} "
              f"q={[d(q,2) for q in qs]}")


def table6_regime():
    print("\n== 6. Regime beyond calendar (cells bin x regime, "
          "regime scale x m / /m) ==")
    print("m      flat    calendar  state(regime)  both(4 groups)")
    for m in [F(1), F(5, 4), F(3, 2), F(2), F(3)]:
        dists = phase_dists([F(1) / m, m, F(2) / m, F(2) * m])
        ws = []
        for g in [flat_groups(4), [(0, 1), (2, 3)], [(0, 2), (1, 3)],
                  [(0,), (1,), (2,), (3,)]]:
            ws.append(evaluate_grouping_expected(dists, dists, g, 40)[1])
        print(f"{d(m,2):6} " + "  ".join(d(w, 3) for w in ws))


def table7_shift_boundary():
    print("\n== 7. Issue/target phase shift + bin boundary ==")
    scales = [F(1), F(2), F(4), F(8)]
    cd = phase_dists(scales)
    for shift in range(4):
        test = [cd[(h + shift) % 4] for h in range(4)]
        cov, w, _, _ = evaluate_grouping_expected(
            cd, test, calendar_groups(4, 4), 40)
        covf, wf, _, _ = evaluate_grouping_expected(
            cd, test, flat_groups(4), 40)
        print(f"shift {shift}: per-phase cov {d(cov,3)} wink {d(w,2)} | "
              f"flat cov {d(covf,3)} wink {d(wf,2)}")
    dists = phase_dists([F(1), F(4), F(4), F(1)])
    for name, g in [("calendar bins", [(0, 1), (2, 3)]),
                    ("shifted bins", [(3, 0), (1, 2)]),
                    ("flat", flat_groups(4))]:
        cov, w, _, _ = evaluate_grouping_expected(dists, dists, g, 40)
        print(f"boundary {name}: cov {d(cov,3)} wink {d(w,3)}")


def table8_selection():
    print("\n== 8. Post-hoc stability threshold (80 settings) ==")
    s = selection_bias_census()
    print(f"calendar wins overall {s['overall_wins']}/{s['n']}; "
          f"pre-registered stable>=3/4: {s['pre_wins']}/{s['pre_n']}; "
          f"post-hoc best threshold: {d(s['posthoc_rate'],3)} "
          f"on {s['posthoc_n']} settings")
    dist = score_dist(F(4), "twopoint")
    q = optimal_q(dist)
    print(f"heavy-tail check: optimal q {d(q,2)} cov {d(coverage(dist,q),3)} "
          f"wink {d(winkler(dist,q),3)} vs q=scale wink "
          f"{d(winkler(dist, F(4)),3)}")


if __name__ == "__main__":
    table1_census()
    table2_heterogeneity()
    table3_finite_n()
    table4_drift()
    table5_noisy_state()
    table6_regime()
    table7_shift_boundary()
    table8_selection()
