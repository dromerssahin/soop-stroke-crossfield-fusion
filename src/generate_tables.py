"""Reproduce P01 publication tables and a shuffled-label audit from locked artifacts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, norm, random_table, rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
from .metrics import bootstrap_metrics, delong_roc_test
from . import train_eval_models as phase3

OUT = PROJECT / "outputs"
DATA = OUT / "inputs"
LOCK = OUT / "phase3_modeling"
KEY = phase3.KEY
TARGET = phase3.TARGET
DEV = "1.5T_nested_oof"
TEST = "3.0T_holdout"
HOLDOUT = "intra-institutional cross-field-strength scanner-domain holdout (1.5T → 3.0T)"
FAMILIES = dict(zip(dict.fromkeys(spec.family for spec in phase3.SPECS), (
    "ClinGeo", "Radiomics core", "Core+Shell", "DINOv2", "Early fusion", "Late Stack [Primary]",
    "Gated Attention [GPU]", "NIHSS+ClinGeo", "NIHSS+Imaging",
), strict=True))
CLIN, CORE, RAD, DINO, EARLY, STACK, GATED, NIHSS, PLUS = FAMILIES
PRED_FILES = {DEV: "oof_predictions_15t.parquet", TEST: "holdout_predictions_3t.parquet"}


def read_json(path):
    return json.loads(path.read_text())


def locked_cohort():
    return phase3.load_inputs(DATA / "soop_image_features.parquet", DATA / "soop_cohort_manifest.csv")


def permutation_seed(seed, *, train, hold, columns):
    spec, = [spec for spec in phase3.SPECS if spec.family == STACK]
    train_y, hold_y = phase3.labels(train), phase3.labels(hold)
    with threadpool_limits(limits=1):
        shuffled = np.random.default_rng(seed).permutation(train_y)
        oof, *_ = phase3.nested_oof(train, shuffled, columns, "cpu", [spec], tag=f"Null {seed}")
        final = phase3.tune_fit(spec, train, shuffled, columns, "cpu").model
        row = {"seed": seed, DEV: roc_auc_score(shuffled, oof[spec.name]),
               TEST: roc_auc_score(hold_y, final.predict(hold))}
    print("Completed null seed " + json.dumps(row), flush=True)
    return row


def permutation_audit(train, hold, columns, *, workers=1):
    """Repeat the original four-expert stack with shuffled development labels only."""
    seeds = range(101, 121)
    run = partial(permutation_seed, train=train, hold=hold, columns=columns)
    if workers == 1:
        rows = list(map(run, seeds))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run, seeds))
    return write_permutation_audit(hold, rows)


def write_permutation_audit(hold, rows):
    if [row["seed"] for row in rows] != list(range(101, 121)):
        raise ValueError("Expected all 20 independently shuffled seeds in order")
    previous = pd.read_parquet(LOCK / "permutation_predictions.parquet")
    prior = {s: float(roc_auc_score(g.y_evaluated, g.probability)) for s, g in previous.groupby("split")}
    null = {}
    for split, prior_split in ((DEV, "1.5T"), (TEST, "3.0T")):
        values = np.array([r[split] for r in rows])
        null[split] = {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                       "empirical_percentiles_2_5_97_5": np.quantile(values, [.025, .975]).tolist(),
                       "observed_min_max": [float(values.min()), float(values.max())],
                       "repeats_at_or_below_phase3_seed": int((values <= prior[prior_split]).sum()),
                       "outside_original_gate": int(np.sum((values < .42) | (values > .58)))}

    def hm(positive, negative):
        # Hanley–McNeil at A=.5: Q1=Q2=1/3, so variance=(n+1)/(12*n_pos*n_neg).
        se = np.sqrt((positive + negative + 1) / (12 * positive * negative))
        z = (prior["3.0T"] - .5) / se
        return {"positive": positive, "negative": negative, "se": float(se),
                "z_for_phase3_seed": float(z), "two_sided_normal_p": float(2 * norm.sf(abs(z)))}

    positive = int(hold[TARGET].sum())
    report = {
        "pipeline": next(spec.name for spec in phase3.SPECS if spec.family == STACK),
        "design": "Exact Phase 3 sklearn four-expert stack, re-fitted solely to shuffled 1.5T targets. "
                  "1.5T OOF evaluated against its shuffled labels. 3.0T predictions evaluated against frozen observed labels.",
        "local_software_versions": {name: version(name) for name in ("scikit-learn", "scipy", "numpy", "pandas", "pyarrow")},
        "reference": "Hanley and McNeil (1982), https://doi.org/10.1148/radiology.143.1.7063747",
        "input_sha256": {"image_features": phase3.hash_file(DATA / "soop_image_features.parquet"),
                         "manifest": phase3.hash_file(DATA / "soop_cohort_manifest.csv"),
                         "seed42_predictions": hashlib.sha256((LOCK / "permutation_predictions.parquet").read_bytes()).hexdigest()},
        "original_gate": {"interval": [.42, .58], "original_auc": prior,
                          "original_3T_pass": .42 <= prior["3.0T"] <= .58},
        "seeds": rows, "null": null, "hanley_mcneil_observed": hm(positive, len(hold) - positive),
        "hanley_mcneil_requested_80_64": hm(80, 64),
        "interpretation": "Post hoc characterization of null variability, preserving the original gate result. "
                          "The normal approximation describes compatibility with chance and cannot prove absence of leakage.",
    }
    path = OUT / "audits" / "phase4_permutation_20x.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def export_table(table, directory, filename, title, note="", *, display=None):
    directory.mkdir(parents=True, exist_ok=True)
    table = table.fillna("—")
    table.to_csv(directory / f"{filename}.csv", index=False)
    display = table if display is None else display
    lines = [[str(v).replace("|", r"\|").replace("\n", " ") for v in row]
             for row in [display.columns.tolist(), *display.itertuples(index=False, name=None)]]
    lines.insert(1, ["---"] * len(display.columns))
    (directory / f"{filename}.md").write_text(
        f"# {title}\n\n" + "\n".join("| " + " | ".join(row) + " |" for row in lines)
        + f"\n\n{note}\n")


def number(x, digits=3):
    return f"{x:.{digits}f}" if pd.notna(x) and np.isfinite(x) else "—"


def p_format(p):
    return f"{p:.4f}" if p >= .0001 else f"{p:.2e}"


def ci(estimate, low, high):
    return f"{estimate:.3f} [{low:.3f}, {high:.3f}]"


def ci_entry(entry):
    return ci(entry["estimate"], entry["ci_low"], entry["ci_high"])


def cohort_characteristics(left, right, headings, *, total=None, imaging=True):
    groups = [left, right] + ([total] if total is not None else [])
    rows = []

    def add(label, values, test="—", p="—"):
        rows.append([label, *values, test, p])

    def continuous(label, series):
        values = [s.dropna().astype(float) for s in series]
        medians = [f"{m:.2f} [{q1:.2f}, {q3:.2f}] (n={len(s)})" if len(s) else "—"
                   for s in values for q1, m, q3 in [s.quantile([.25, .5, .75])]]
        p = mannwhitneyu(*values[:2], alternative="two-sided").pvalue if all(map(len, values[:2])) else None
        add(label, medians, "Mann–Whitney U" if p is not None else "—", p_format(p) if p is not None else "—")
        if any(s.isna().any() for s in series):
            missing = [s.isna() for s in series]
            add(f"{label} missing", [frequency(s.sum(), len(s)) for s in missing])

    def frequency(n, denom):
        return f"{n} ({100*n/denom:.1f}%)" if denom else "—"

    def categorical(label, series, levels=None, binary=False):
        values = [s.fillna("Missing").astype(str) for s in series]
        if levels is None:
            levels = sorted(set().union(*(set(s) for s in values)) - {"Missing"})
        if any(s.eq("Missing").any() for s in values):
            levels = [*levels, "Missing"]
        counts = np.array([[s.eq(level).sum() for level in levels] for s in values])
        if not np.array_equal(counts.sum(axis=1), [len(s) for s in values]):
            raise ValueError(f"Incomplete categories for {label}")
        comparison = counts[:2, [i for i, k in enumerate(levels) if k != "Missing"]]
        test, p = categorical_p(comparison)
        for i, level in enumerate(levels):
            if binary and level == "No":
                continue
            name = label if binary and level == "Yes" else f"{label} — {level}"
            mark = (binary and level == "Yes") or (not binary and i == 0)
            add(name, [frequency(n, len(s)) for n, s in zip(counts[:, i], values)],
                test if mark else "—", p if mark else "—")

    def binary(label, series):
        categorical(label, [s.astype("Int64").map({0: "No", 1: "Yes"}) for s in series], ["Yes", "No"], binary=True)

    def column(name):
        return [g[name] for g in groups]

    def cutoff(series, minimum):
        return [s.ge(minimum).where(s.notna()) for s in series]

    add("Participants", [str(len(g)) for g in groups])
    continuous("Age, years", column("age"))
    categorical("Sex", column("sex"))
    binary("Prior stroke", column("priorstroke"))
    continuous("NIHSS", column("nihss"))
    for value in (10, 15):
        binary(f"NIHSS ≥{value}", cutoff(column("nihss"), value))
    categorical("Discharge mRS", [s.astype("Int64").astype(object) for s in column("mrs_discharge")],
                list(map(str, range(7))))
    binary("Unfavorable mRS 3–6", cutoff(column("mrs_discharge"), 3))
    binary("Discharge mortality (mRS 6)", cutoff(column("mrs_discharge"), 6))
    categorical("Etiology", column("etiology"))
    categorical("Scanner model", column("scanner_model"))
    if imaging:
        continuous("Acute lesion volume, mL", column("acute_lesion_vol_ml"))
        binary("Chronic lesion mask present", column("has_chronic_mask"))
        continuous("Chronic lesion volume when mask present, mL",
                   [g.chronic_lesion_vol_ml[g.has_chronic_mask.eq(1)] for g in groups])
        continuous("Acute lesion components", column("acute_lesion_components"))
    else:
        binary("Chronic mask listed in manifest", [g.chronic_mask_url.notna().astype(int) for g in groups])
        categorical("Field strength (T)", column("field_strength"))
    return pd.DataFrame(rows, columns=["Characteristic", *headings, "Test", "p (unadjusted)"])


def categorical_p(counts):
    counts = counts[:, counts.sum(axis=0) > 0]
    if counts.shape[1] < 2 or (counts.sum(axis=1) == 0).any():
        return "—", "—"
    if counts.shape == (2, 2):
        return "Fisher exact", p_format(fisher_exact(counts).pvalue)
    _, p, _, expected = chi2_contingency(counts, correction=False)
    if (expected >= 5).all():
        return "Pearson χ²", p_format(p)
    margins = random_table(counts.sum(axis=1), counts.sum(axis=0))
    simulations = margins.rvs(size=20000, random_state=np.random.default_rng(42))
    p = (1 + np.count_nonzero(margins.logpmf(simulations) <= margins.logpmf(counts) + 1e-10)) / 20001
    return "Fisher–Freeman–Halton (Monte Carlo)", p_format(p)


def model_metrics():
    metrics = pd.read_csv(LOCK / "model_comparison_table.csv")
    if len(metrics) != 52 or metrics.groupby("split").model.nunique().to_dict() != {DEV: 26, TEST: 26}:
        raise ValueError("Unexpected recipe count")
    return metrics


def family_winners(metrics):
    winner = metrics[metrics.split.eq(DEV) & metrics.selected_family_winner].set_index("family").model
    if set(winner.index) != set(FAMILIES) or not winner.index.is_unique:
        raise ValueError("Expected nine Phase 3 family winners")
    return winner.to_dict()


def predictions():
    return {split: pd.read_parquet(LOCK / name) for split, name in PRED_FILES.items()}


def paired_frame(pred):
    y = pred[[KEY, "y_true"]].drop_duplicates().set_index(KEY).y_true
    wide = pred.pivot(index=KEY, columns="model", values="probability")
    if (not y.index.is_unique or not y.index.difference(wide.index).empty
            or not np.isfinite(wide.to_numpy()).all()):
        raise ValueError("Incompatible locked predictions for paired analysis")
    return y.reindex(wide.index), wide


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def extended_delong(all_predictions, winners):
    original = pd.read_csv(LOCK / "delong_tests.csv")
    rows = []
    for split, pred in all_predictions.items():
        y, wide = paired_frame(pred)
        subgroup = original[original.split.eq(split)]
        pairs = list(subgroup[["comparison", "model_a", "model_b"]].itertuples(index=False, name=None))
        new = [(f"Gated Attention vs {FAMILIES[b]}", winners[GATED], winners[b])
               for b in (CLIN, CORE, RAD, DINO, STACK, NIHSS)]
        new += [("Late Stack vs NIHSS+ClinGeo", winners[STACK], winners[NIHSS])]
        for label, a, b in pairs + new:
            fit = delong_roc_test(y, wide[a], wide[b])
            delta, z = fit["delta_auc"], fit["z_stat"]
            # Recover the paired DeLong SE from z. For a zero difference, derive it directly.
            if z:
                se = abs(delta / z)
            else:
                pos = y.to_numpy() == 1
                diff = (wide[a].to_numpy()[pos, None] - wide[a].to_numpy()[None, ~pos])
                diff_b = (wide[b].to_numpy()[pos, None] - wide[b].to_numpy()[None, ~pos])
                mid = (np.sign(diff) - np.sign(diff_b)) / 2
                se = np.sqrt(mid.mean(axis=0).var(ddof=1) / (~pos).sum()
                             + mid.mean(axis=1).var(ddof=1) / pos.sum())
            rows.append({"comparison": label, "split": split, "model_a": a, "model_b": b, **fit,
                         "delta_ci_low": delta - 1.959964 * se, "delta_ci_high": delta + 1.959964 * se,
                         "delta_brier": ((wide[a]-y)**2).mean() - ((wide[b]-y)**2).mean()})
    result = pd.DataFrame(rows)
    result["p_holm"] = result.groupby("split").p_value.transform(holm)
    reconciled = result.merge(original, on=["comparison", "split", "model_a", "model_b"])
    if len(reconciled) != 10 or not np.allclose(reconciled.p_value_x, reconciled.p_value_y):
        raise ValueError("Recomputed DeLong tests disagree with Phase 3")
    return result


def performance(metrics, calibration, *, winners_only):
    out = []
    for model, group in metrics.groupby("model", sort=False):
        dev, test = (group.set_index("split").loc[s] for s in (DEV, TEST))
        if winners_only and not dev.selected_family_winner:
            continue
        row = {"Family": FAMILIES[dev.family], "Recipe": dev.algorithm}
        if not winners_only:
            row["Family winner selected on 1.5T"] = "Yes" if dev.selected_family_winner else "No"
            row["1.5T n"] = int(dev.n)
            row["3.0T n"] = int(test.n)
        for prefix, src, s in (("1.5T OOF", dev, DEV), ("3.0T holdout", test, TEST)):
            for col, label in (("roc_auc", "AUC"), ("average_precision", "AP"), ("brier", "Brier"),
                               ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
                               ("ppv", "PPV"), ("npv", "NPV"), ("f1", "F1"), ("accuracy", "Accuracy")):
                if winners_only and s == DEV and col != "roc_auc":
                    continue
                row[f"{prefix} {label} [95% CI]"] = ci(*(src[f"{col}_{suffix}"] for suffix in ("estimate", "ci_low", "ci_high")))
            if s == TEST or not winners_only:
                for key in ("intercept", "slope"):
                    row[f"{prefix} calibration {key} [95% CI]"] = ci_entry(calibration[s][model][key])
            if not winners_only:
                row[f"{prefix} ECE"] = number(src.ece)
        row["Frozen 1.5T threshold for 3.0T"] = number(test.threshold, 6)
        out.append(row)
    return pd.DataFrame(out)


def delong_display(results):
    names = {"perilesional_shell": "Core+Shell vs Radiomics core",
             "fusion_vs_clinical": "Late Stack vs ClinGeo",
             "fusion_vs_radiomics": "Late Stack vs Core+Shell",
             "fusion_vs_dino": "Late Stack vs DINOv2",
             "increment_over_NIHSS": "NIHSS+Imaging vs NIHSS+ClinGeo"}
    table = results.assign(comparison=results.comparison.replace(names),
                           split=results.split.map({DEV: "1.5T nested OOF", TEST: "3.0T holdout"}))
    return pd.DataFrame({
        "Comparison (A vs B)": table.comparison, "Split": table.split,
        "AUC A": table.auc_a.map(number), "AUC B": table.auc_b.map(number),
        "ΔAUC [95% CI]": [ci(*r) for r in table[["delta_auc", "delta_ci_low", "delta_ci_high"]].itertuples(index=False, name=None)],
        "ΔBrier": table.delta_brier.map(lambda v: number(v, 4)),
        "p (paired)": table.p_value.map(p_format), "p (Holm)": table.p_holm.map(p_format),
    })


def spearman_ci(mrs, probs):
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(mrs), (2000, len(mrs)))
    ranks = [rankdata(x[idx], axis=1) for x in (mrs, probs)]
    a, b = [x - x.mean(axis=1, keepdims=True) for x in ranks]
    reps = (a*b).sum(axis=1) / np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    return np.quantile(reps, [.025, .975])


def secondary_table(hold, pred, winners):
    audit = read_json(LOCK / "subgroup_and_secondary_audit.json")
    rows = []
    for family in (STACK, GATED, NIHSS):
        model = winners[family]
        model_pred = pred[pred.model.eq(model)].set_index(KEY).reindex(hold.index)
        p = model_pred.probability.to_numpy()
        s = audit[model]
        row = {"Model": FAMILIES[family]}
        for name, group in s["scanner_subgroups"].items():
            suffix = f"{name} (n={group['n']})"
            row[f"{suffix} AUC [95% CI]"] = ci_entry(group["metrics"]["roc_auc"])
            row[f"{suffix} Brier [95% CI]"] = ci_entry(group["metrics"]["brier"])
        rho = s["ordinal_mrs"]
        row["Spearman ρ [95% CI]"] = ci(rho["rho"], *spearman_ci(hold.mrs_discharge.to_numpy(), p))
        row["Spearman p"] = p_format(rho["p_value"])
        mortality = hold.mrs_discharge.eq(6)
        auc = bootstrap_metrics(mortality, p, model_pred.threshold.to_numpy())["roc_auc"]
        if not np.isclose(auc["estimate"], s["mortality_auc"]):
            raise ValueError("Mortality endpoint differs from the Phase 3 audit")
        row[f"Mortality AUC [95% CI] ({mortality.sum()} deaths)"] = ci_entry(auc)
        rows.append(row)
    return pd.DataFrame(rows)


def make_tables(train, hold, directory=OUT / "tables"):
    included = pd.concat([train, hold])
    manifest = pd.read_csv(DATA / "soop_cohort_manifest.csv").set_index(KEY)
    manifest["age"] = pd.to_numeric(manifest.age.replace("89+", "90"), errors="raise")
    excluded = manifest.loc[sorted(set(manifest.index) - set(included.index))]
    export_table(cohort_characteristics(train, hold, ["1.5T development (n=469)", "3.0T holdout (n=144)",
                 "Total included (n=613)"], total=included), directory, "table1_cohort_characteristics",
                 "Table 1. Cohort characteristics",
                 f"3.0T is an {HOLDOUT}. Continuous values are median [Q1, Q3]. "
                 "Age 89+ was encoded as 90. Percentages use the cohort denominator. Tests exclude missing values. "
                 "Categorical p values test the whole distribution, with 20,000 fixed-margin draws for sparse multi-level tables. "
                 "P values are descriptive and unadjusted. Chronic volume is conditional on chronic mask presence.")
    export_table(cohort_characteristics(excluded, manifest.loc[included.index],
                 ["Voxel-cap exclusions (n=7)", "Included (n=613)"], imaging=False), directory,
                 "table1b_consort_exclusions", "Table 1b. Voxel-cap exclusions",
                 "The seven exclusions exceeded 24 million projected isotropic voxels. "
                 "Counts use the column denominator. Tests exclude missing values. "
                 "This small, unadjusted comparison cannot rule out selection bias.")
    metrics = model_metrics()
    winners = family_winners(metrics)
    preds = predictions()
    for split, cohort in ((DEV, train), (TEST, hold)):
        y, wide = paired_frame(preds[split])
        if not y.sort_index().equals(cohort[TARGET].sort_index()) or wide.shape != (len(cohort), 26):
            raise ValueError("Prediction IDs or outcomes differ from the locked cohort")
    calibration = read_json(LOCK / "calibration_curves.json")
    comparisons = extended_delong(preds, winners)
    incremental = comparisons[comparisons.split.eq(TEST)
                              & comparisons.comparison.eq("increment_over_NIHSS")].iloc[0]
    export_table(performance(metrics, calibration, winners_only=True), directory, "table2_model_performance",
                 "Table 2. Performance of the nine development-selected family winners",
                 f"The 3.0T set was an {HOLDOUT}. AP is average precision. "
                 "For 3.0T, classification metrics use frozen 1.5T OOF Youden thresholds. "
                 "Late Stack is primary and Gated Attention is the secondary GPU arm. "
                 f"Adding imaging to NIHSS+ClinGeo changed holdout AUROC by {incremental.delta_auc:+.3f} "
                 f"(paired p={incremental.p_value:.3f}).")
    export_table(performance(metrics, calibration, winners_only=False), directory, "tableS1_all26_recipes",
                 "Table S1. Performance of all 26 locked recipes",
                 "1.5T classification metrics use outer-fold-specific thresholds. "
                 "Discrimination and classification CIs use the 2,000-draw patient bootstrap. "
                 "Calibration intercept and slope use Wald CIs.")
    export_table(secondary_table(hold, preds[TEST], winners), directory, "table3_subgroups_secondary",
                 "Table 3. 3.0T scanner subgroups and discharge outcomes",
                 "Scanner and mortality AUC and Brier CIs use class-stratified patient bootstrap where applicable. "
                 "Ordinal mRS correlations use paired patient bootstrap CIs. Each uses 2,000 replicates.")
    export_table(comparisons, directory, "table_delong_extended",
                 "Extended paired DeLong comparisons",
                 "Holm adjustment is over 12 comparisons separately within each split. Pooled OOF tests are exploratory. "
                 "Paired two-sided difference tests and Wald difference CIs do not establish equivalence. "
                 "An equivalence margin was not prespecified. [DeLong et al.](https://pubmed.ncbi.nlm.nih.gov/3203132)",
                 display=delong_display(comparisons))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Reuse the existing permutation audit")
    parser.add_argument("--permutation-workers", type=int, default=1, help="Parallel CPU workers for the 20 null seeds")
    args = parser.parse_args()
    if args.permutation_workers < 1:
        parser.error("--permutation-workers must be positive")
    train, hold, columns = locked_cohort()
    make_tables(train, hold)
    if not args.tables_only:
        permutation_audit(train, hold, columns, workers=args.permutation_workers)


if __name__ == "__main__":
    main()
