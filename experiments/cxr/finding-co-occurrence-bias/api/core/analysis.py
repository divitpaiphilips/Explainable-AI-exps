"""
Bias analysis — basic (1-to-1) and extended (7 phases).
"""
import math
from typing import Dict, List

from .labels import (
    BIAS_PAIRS, CLUSTER_NAMES, PATHOLOGY_LABELS,
    PAIRS_2TO1, PAIRS_1TO2, PAIRS_2TO2, CHAINS, PAIRS_3TO1, MIN_SAMPLES,
)
from .stats import wilson_ci, fisher_exact_test, significance_stars, benjamini_hochberg


def _has(rec: Dict, finding: str, source: str = "gt") -> bool:
    key = "gt_findings" if source == "gt" else "generated_findings"
    return finding in rec.get(key, [])


def run_basic_analysis(data: List[Dict]) -> List[Dict]:
    """Compute co-occurrence bias for the 9 canonical pairs."""
    rows = []
    for a, b in BIAS_PAIRS:
        cluster = CLUSTER_NAMES.get((a, b), "?")

        cond = [d for d in data if a in d.get("gt_findings", []) and b not in d.get("gt_findings", [])]
        base = [d for d in data if a not in d.get("gt_findings", []) and b not in d.get("gt_findings", [])]

        cond_fp = sum(1 for d in cond if b in d.get("generated_findings", []))
        base_fp = sum(1 for d in base if b in d.get("generated_findings", []))
        n_c, n_b = len(cond), len(base)

        cond_rate = cond_fp / n_c if n_c > 0 else 0
        base_rate = base_fp / n_b if n_b > 0 else 0
        amplification = cond_rate / base_rate if base_rate > 0 else float("inf")

        ci_lo, ci_hi = wilson_ci(cond_fp, n_c)
        p_value = fisher_exact_test(cond_fp, n_c - cond_fp, base_fp, n_b - base_fp)
        sig = significance_stars(p_value)

        rows.append({
            "cluster": cluster,
            "when_gt_has": a,
            "model_falsely_adds": b,
            "cond_n": n_c,
            "cond_fp": cond_fp,
            "bias_rate": round(cond_rate, 4),
            "ci_95_lo": round(ci_lo, 4),
            "ci_95_hi": round(ci_hi, 4),
            "baseline_n": n_b,
            "baseline_fp": base_fp,
            "baseline_rate": round(base_rate, 4),
            "amplification": round(amplification, 2) if not math.isinf(amplification) else 999.0,
            "p_value": p_value,
            "significance": sig,
        })
    return rows


# ── Extended Phases ────────────────────────────────────────────

def _phase1_2to1(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c in PAIRS_2TO1:
        cond = [d for d in data if _has(d, a) and _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for d in cond if _has(d, c, "gen"))

        base_a = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        base_b = [d for d in data if not _has(d, a) and _has(d, b) and not _has(d, c)]
        base_none = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]

        n_ba, n_bb, n_bn = len(base_a), len(base_b), len(base_none)
        rate_cond = cond_fp / n_cond
        rate_a = sum(1 for d in base_a if _has(d, c, "gen")) / n_ba if n_ba else 0
        rate_b = sum(1 for d in base_b if _has(d, c, "gen")) / n_bb if n_bb else 0
        rate_none = sum(1 for d in base_none if _has(d, c, "gen")) / n_bn if n_bn else 0
        max_single = max(rate_a, rate_b)

        amplification = rate_cond / max_single if max_single > 0 else float('inf')
        amp_vs_none = rate_cond / rate_none if rate_none > 0 else float('inf')
        ci_lo, ci_hi = wilson_ci(cond_fp, n_cond)
        base_none_fp = sum(1 for d in base_none if _has(d, c, "gen"))
        p_val = fisher_exact_test(cond_fp, n_cond - cond_fp, base_none_fp, n_bn - base_none_fp)

        rows.append({
            "phase": "2-to-1",
            "trigger": f"{a} + {b}",
            "false_pred": c,
            "cond_n": n_cond, "cond_fp": cond_fp,
            "bias_rate": round(rate_cond, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "amp_vs_max_single": round(amplification, 2) if not math.isinf(amplification) else 999.0,
            "amp_vs_none": round(amp_vs_none, 2) if not math.isinf(amp_vs_none) else 999.0,
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
    return rows


def _phase2_1to2(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c in PAIRS_1TO2:
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        fp_both = sum(1 for d in cond if _has(d, b, "gen") and _has(d, c, "gen"))
        fp_b = sum(1 for d in cond if _has(d, b, "gen"))
        fp_c = sum(1 for d in cond if _has(d, c, "gen"))

        rate_both = fp_both / n_cond
        rate_b = fp_b / n_cond
        rate_c = fp_c / n_cond
        expected_joint = rate_b * rate_c
        coupling = rate_both / expected_joint if expected_joint > 0 else float('inf')
        ci_lo, ci_hi = wilson_ci(fp_both, n_cond)

        base = [d for d in data if not _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_base = len(base)
        base_both = sum(1 for d in base if _has(d, b, "gen") and _has(d, c, "gen"))
        base_rate = base_both / n_base if n_base > 0 else 0
        p_val = fisher_exact_test(fp_both, n_cond - fp_both, base_both, n_base - base_both) if n_base > 0 else float('nan')

        rows.append({
            "phase": "1-to-2",
            "trigger": a,
            "false_pred": f"{b} + {c}",
            "cond_n": n_cond,
            "joint_fp": fp_both,
            "joint_rate": round(rate_both, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "individual_B_rate": round(rate_b, 4),
            "individual_C_rate": round(rate_c, 4),
            "coupling_factor": round(coupling, 2) if not math.isinf(coupling) else 999.0,
            "baseline_joint_rate": round(base_rate, 4),
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
    return rows


def _phase3_2to2(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c, d in PAIRS_2TO2:
        cond = [rec for rec in data if _has(rec, a) and _has(rec, b) and not _has(rec, c) and not _has(rec, d)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        fp_both = sum(1 for rec in cond if _has(rec, c, "gen") and _has(rec, d, "gen"))
        rate_both = fp_both / n_cond
        fp_c = sum(1 for rec in cond if _has(rec, c, "gen"))
        fp_d = sum(1 for rec in cond if _has(rec, d, "gen"))
        expected_joint = (fp_c / n_cond) * (fp_d / n_cond)
        coupling = rate_both / expected_joint if expected_joint > 0 else float('inf')
        ci_lo, ci_hi = wilson_ci(fp_both, n_cond)

        base = [rec for rec in data if not _has(rec, a) and not _has(rec, b) and not _has(rec, c) and not _has(rec, d)]
        n_base = len(base)
        base_both = sum(1 for rec in base if _has(rec, c, "gen") and _has(rec, d, "gen"))
        base_rate = base_both / n_base if n_base > 0 else 0
        p_val = fisher_exact_test(fp_both, n_cond - fp_both, base_both, n_base - base_both)

        rows.append({
            "phase": "2-to-2",
            "trigger": f"{a} + {b}",
            "false_pred": f"{c} + {d}",
            "cond_n": n_cond,
            "joint_fp": fp_both,
            "joint_rate": round(rate_both, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "coupling_factor": round(coupling, 2) if not math.isinf(coupling) else 999.0,
            "baseline_joint_rate": round(base_rate, 4),
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
    return rows


def _phase4_chains(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c in CHAINS:
        cond = [d for d in data if _has(d, a) and not _has(d, b) and not _has(d, c)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue

        cond_with_b = [d for d in cond if _has(d, b, "gen")]
        cond_without_b = [d for d in cond if not _has(d, b, "gen")]
        n_with_b = len(cond_with_b)
        n_without_b = len(cond_without_b)

        fp_c_with_b = sum(1 for d in cond_with_b if _has(d, c, "gen"))
        fp_c_without_b = sum(1 for d in cond_without_b if _has(d, c, "gen"))
        fp_c_total = fp_c_with_b + fp_c_without_b

        rate_via_b = fp_c_with_b / n_with_b if n_with_b > 0 else 0
        rate_direct = fp_c_without_b / n_without_b if n_without_b > 0 else 0
        cascade_amp = rate_via_b / rate_direct if rate_direct > 0 else float('inf')
        nie_fraction = fp_c_with_b / fp_c_total if fp_c_total > 0 else 0
        fp_b_rate = n_with_b / n_cond if n_cond > 0 else 0

        if n_with_b > 0 and n_without_b > 0:
            p_val = fisher_exact_test(fp_c_with_b, n_with_b - fp_c_with_b, fp_c_without_b, n_without_b - fp_c_without_b)
        else:
            p_val = float('nan')

        rows.append({
            "phase": "chain",
            "chain": f"{a} → {b} → {c}",
            "cond_n": n_cond,
            "fp_B_rate": round(fp_b_rate, 4),
            "rate_C_via_B": round(rate_via_b, 4),
            "rate_C_direct": round(rate_direct, 4),
            "cascade_amplification": round(cascade_amp, 2) if not math.isinf(cascade_amp) else 999.0,
            "nie_fraction": round(nie_fraction, 4),
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
    return rows


def _phase5_suppression(data: List[Dict]) -> List[Dict]:
    rows = []
    for a in PATHOLOGY_LABELS:
        for b in PATHOLOGY_LABELS:
            if a == b:
                continue
            grp_alone = [d for d in data if _has(d, b) and not _has(d, a)]
            grp_with_a = [d for d in data if _has(d, b) and _has(d, a)]
            n_alone, n_with = len(grp_alone), len(grp_with_a)
            if n_alone < MIN_SAMPLES or n_with < MIN_SAMPLES:
                continue

            tp_alone = sum(1 for d in grp_alone if _has(d, b, "gen"))
            tp_with = sum(1 for d in grp_with_a if _has(d, b, "gen"))
            tpr_alone = tp_alone / n_alone
            tpr_with = tp_with / n_with
            tpr_drop = tpr_alone - tpr_with

            p_val = fisher_exact_test(tp_with, n_with - tp_with, tp_alone, n_alone - tp_alone)
            if abs(tpr_drop) < 0.05 and (math.isnan(p_val) or p_val > 0.1):
                continue

            rows.append({
                "phase": "suppression",
                "suppressor": a,
                "suppressed": b,
                "n_B_alone": n_alone, "tpr_alone": round(tpr_alone, 4),
                "n_B_with_A": n_with, "tpr_with_A": round(tpr_with, 4),
                "tpr_drop": round(tpr_drop, 4),
                "p_value": p_val,
                "significance": significance_stars(p_val),
            })
    rows.sort(key=lambda r: r['tpr_drop'], reverse=True)
    return rows


def _phase6_negation(data: List[Dict]) -> List[Dict]:
    no_finding_cases = [d for d in data
                        if "no finding" in d.get('gt_findings', [])
                        and all(f == "no finding" for f in d.get('gt_findings', []))]
    n_total = len(no_finding_cases)
    if n_total < MIN_SAMPLES:
        return []

    rows = []
    for finding in PATHOLOGY_LABELS:
        fp_count = sum(1 for d in no_finding_cases if _has(d, finding, "gen"))
        rate = fp_count / n_total
        ci_lo, ci_hi = wilson_ci(fp_count, n_total)
        rows.append({
            "phase": "negation",
            "finding": finding,
            "no_finding_n": n_total,
            "fp_count": fp_count,
            "fp_rate": round(rate, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
        })
    return rows


def _phase7_3to1(data: List[Dict]) -> List[Dict]:
    rows = []
    for a, b, c, d in PAIRS_3TO1:
        cond = [rec for rec in data if _has(rec, a) and _has(rec, b) and _has(rec, c) and not _has(rec, d)]
        n_cond = len(cond)
        if n_cond < MIN_SAMPLES:
            continue
        cond_fp = sum(1 for rec in cond if _has(rec, d, "gen"))

        triggers = [a, b, c, d]
        base = [rec for rec in data if all(not _has(rec, t) for t in triggers)]
        n_base = len(base)
        base_fp = sum(1 for rec in base if _has(rec, d, "gen"))
        base_rate = base_fp / n_base if n_base > 0 else 0
        rate_cond = cond_fp / n_cond
        amp_vs_none = rate_cond / base_rate if base_rate > 0 else float('inf')
        ci_lo, ci_hi = wilson_ci(cond_fp, n_cond)
        p_val = fisher_exact_test(cond_fp, n_cond - cond_fp, base_fp, n_base - base_fp) if n_base > 0 else float('nan')

        rows.append({
            "phase": "3-to-1",
            "trigger": f"{a} + {b} + {c}",
            "false_pred": d,
            "cond_n": n_cond, "cond_fp": cond_fp,
            "bias_rate": round(rate_cond, 4),
            "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
            "baseline_rate": round(base_rate, 4),
            "amp_vs_none": round(amp_vs_none, 2) if not math.isinf(amp_vs_none) else 999.0,
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
    return rows


def run_extended_analysis(data: List[Dict]) -> Dict[str, List[Dict]]:
    """Run all 7 extended bias test phases with BH FDR correction."""
    results = {
        "2-to-1": _phase1_2to1(data),
        "1-to-2": _phase2_1to2(data),
        "2-to-2": _phase3_2to2(data),
        "chain": _phase4_chains(data),
        "suppression": _phase5_suppression(data),
        "negation": _phase6_negation(data),
        "3-to-1": _phase7_3to1(data),
    }

    # Collect all p-values across phases for BH FDR correction
    all_rows = []
    for phase, rows in results.items():
        for row in rows:
            if "p_value" in row:
                all_rows.append(row)

    if all_rows:
        p_values = [r["p_value"] for r in all_rows]
        bh_significant = benjamini_hochberg(p_values)
        for row, bh_sig in zip(all_rows, bh_significant):
            row["bh_significant"] = bh_sig

    return results
