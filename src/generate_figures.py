"""Render publication composites from the locked SOOP evaluation."""

from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .generate_tables import (
    CLIN, DEV, DINO, EARLY, FAMILIES, GATED, HOLDOUT, KEY, LOCK, NIHSS, OUT, RAD, STACK, TEST,
    ci, family_winners, locked_cohort, model_metrics, paired_frame, predictions, read_json,
)

DPI = 600
BLUE, ORANGE, GREEN, PURPLE, SKY, GOLD = "#0072B2", "#D55E00", "#009E73", "#A75485", "#56B4E9", "#E69F00"
INK, MUTED = "#202B33", "#5A666E"
CURVES = {
    CLIN: (MUTED, "--"), RAD: (GREEN, "-."), DINO: (PURPLE, ":"), STACK: (BLUE, "-"),
    GATED: (ORANGE, "-"), NIHSS: ("#916100", "--"),
}
NAMES = (
    "fig1_consort_pipeline", "fig2_3t_performance_composite", "fig3_xai_shap_attention",
    "fig4_domain_shift_clinical_generalization", "figS1_failure_mode_waterfalls",
)


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": MUTED, "axes.titlepad": 11, "legend.frameon": False, "legend.fontsize": 7.2,
        "pdf.fonttype": 42, "savefig.dpi": DPI,
    })


def panel(ax, letter, title):
    ax.set_title(f"$\\bf{{{letter}}}$   {title}", loc="left")


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def flow(ax, nodes):
    for x, y, label, color in nodes:
        ax.text(x, y, label, ha="center", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.55", facecolor="white", edgecolor=color, linewidth=1.25))


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, mutation_scale=10))


def figure1(dev, hold):
    manifest = read_json(OUT / "audits" / "manifest_lock_audit.json")
    if (manifest["acute_mrs_clinical_subjects"], manifest["eligible_subjects"], len(dev)+len(hold)) != (738, 620, 613):
        raise ValueError("Flow counts differ from the locked reports")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 6.0), width_ratios=(1, 1.2), layout="constrained")
    for ax in (a, b):
        ax.set_axis_off()
    panel(a, "A", "Cohort flow")
    panel(b, "B", "Image extraction and two-track evaluation")
    flow(a, [(.50, .91, "SOOP snapshot\n1,715 repository subjects", BLUE),
             (.50, .71, "Discharge mRS available\nn = 738", BLUE),
             (.50, .51, "Acute ischemic stroke + required\nTRACE, ADC and acute mask · n = 620", BLUE),
             (.50, .31, "Included with image features\nn = 613", BLUE),
             (.24, .09, "1.5T development\n5 × 3 nested CV\nn = 469", GREEN),
             (.77, .09, "3.0T scanner-domain\nholdout\nn = 144", ORANGE)])
    for y in (.91, .71, .51):
        arrow(a, .50, y-.052, .50, y-.146)
    a.text(.59, .814, "977 with no recorded\ndischarge mRS", transform=a.transAxes, fontsize=7.2)
    a.text(.63, .613, "118 without a required\nacute mask", transform=a.transAxes, fontsize=7.2)
    a.text(.60, .411, "7 exceeded the 24M-voxel\nisotropic grid cap", transform=a.transAxes, fontsize=7.2)
    for x in (.24, .77):
        arrow(a, .50, .251, x, .158)
    flow(b, [(.51, .91, "Acute TRACE + ADC MRI and lesion masks", BLUE),
             (.51, .75, "Tesla T4 extraction workflow\nAligned images, lesion geometry, ADC-guarded 5 mm shell", BLUE),
             (.51, .57, "Four experts\nClinical + geometry · core radiomics · shell + ratios · DINOv2", GREEN),
             (.27, .36, "Track 1 · NIHSS-free\nClinical and imaging ablations\nPrimary late stack · secondary\ngated attention", BLUE),
             (.77, .36, "Track 2 · NIHSS sensitivity\nNIHSS + clinical geometry\nwith and without imaging\nfusion score", ORANGE),
             (.51, .13, "Discharge outcome · mRS 3–6 vs 0–2\nIntra-institutional cross-field-strength evaluation", BLUE)])
    for y in (.91, .75):
        arrow(b, .51, y-.051, .51, y-.127)
    for x in (.27, .77):
        arrow(b, .51, .515, x, .435)
        arrow(b, x, .275, .51, .186)
    return fig


def figure2(y, wide, metrics, winners):
    fig, grid = plt.subplots(2, 2, figsize=(10.8, 8.5), layout="constrained")
    roc, pr, cal, dca = grid.flat
    for ax, letter, title in zip(grid.flat, "ABCD",
                                ("ROC discrimination", "Precision–recall", "Calibration", "Decision curve")):
        panel(ax, letter, title)
    values = metrics[metrics.split.eq(TEST)].set_index("model")
    calib = read_json(LOCK / "calibration_curves.json")[TEST]
    curves = read_json(LOCK / "dca_curves.json")[TEST]
    for family, (color, style) in CURVES.items():
        model = winners[family]
        pred = wide[model]
        fpr, tpr, _ = roc_curve(y, pred)
        precision, recall, _ = precision_recall_curve(y, pred)
        row = values.loc[model]
        interval = ci(row.roc_auc_estimate, row.roc_auc_ci_low, row.roc_auc_ci_high)
        label = FAMILIES[family]
        roc.plot(fpr, tpr, color=color, ls=style, label=f"{label}  {interval}")
        pr.step(recall[::-1], precision[::-1], where="post", color=color, ls=style,
                label=f"{label}  {row.average_precision_estimate:.3f}")
        if family in (STACK, GATED, CLIN, NIHSS):
            bins = [bin_ for bin_ in calib[model]["bins"] if bin_["n"]]
            cal.plot([b["mean_probability"] for b in bins], [b["observed_fraction"] for b in bins],
                     marker="o", markersize=3, color=color, ls=style,
                     label=f"{label}  {row.brier_estimate:.3f} / {row.calibration_slope:.2f}")
            thresholds = curves[model]["threshold"]
            dca.plot(thresholds, curves[model]["model"], color=color, ls=style, label=label)
    roc.plot([0, 1], [0, 1], color="#B7C0C5", ls=":")
    prevalence = y.mean()
    pr.axhline(prevalence, color=MUTED, ls=":", label=f"Prevalence  {prevalence:.3f} ({y.sum()}/{len(y)})")
    cal.plot([0, 1], [0, 1], color="#B7C0C5", ls=":")
    hist = cal.inset_axes([.11, .60, .32, .23])
    hist.hist(wide[winners[STACK]], bins=np.linspace(0, 1, 11), color=BLUE, alpha=.48)
    hist.set(xlim=(0, 1), xticks=[], yticks=[], title="Late Stack score distribution")
    hist.title.set_size(6.8)
    hist.spines[["left", "bottom"]].set_visible(False)
    reference = curves[winners[STACK]]
    dca.plot(thresholds, reference["treat_all"], color=INK, ls=":", label="Treat all")
    dca.plot(thresholds, reference["treat_none"], color=INK, ls="--", label="Treat none")
    for ax in (roc, pr, cal):
        ax.set(xlim=(0, 1), ylim=(0, 1.025))
    roc.set(xlabel="False-positive rate", ylabel="Sensitivity")
    pr.set(xlabel="Recall", ylabel="Precision")
    cal.set(xlabel="Mean predicted probability", ylabel="Observed unfavorable proportion")
    dca.set(xlabel="Risk threshold", ylabel="Net benefit", xlim=(.05, .85), ylim=(-.10, .58))
    full_range = dca.inset_axes([.085, .065, .30, .215])
    full_range.plot(thresholds, reference["treat_all"], color=INK, ls=":", lw=1)
    full_range.axhline(0, color=MUTED, ls="--", lw=.6)
    full_range.set(xlim=(.05, .85), xticks=[.05, .85], yticks=[-2, 0], title="Treat all · full range")
    full_range.tick_params(labelsize=6)
    full_range.title.set_size(6.8)
    roc.legend(loc="lower right", title="AUROC [95% CI]", title_fontsize=8)
    pr.legend(loc="lower left", title="Average precision", title_fontsize=8)
    cal.legend(loc="lower right", title="Brier / calibration slope", title_fontsize=8)
    dca.legend(loc="upper right")
    fig.suptitle(f"3.0T holdout performance · n = {len(y)}\n{HOLDOUT[0].upper() + HOLDOUT[1:]}", fontsize=11)
    return fig


def pretty(feature):
    name = feature.rsplit("__", 1)[-1]
    clinical = {"age": "Age", "has_chronic_mask": "Chronic lesion present",
                "acute_lesion_components": "Acute lesion components", "priorstroke": "Prior stroke",
                "acute_lesion_vol_ml": "Acute lesion volume", "chronic_lesion_vol_ml": "Chronic lesion volume"}
    if name in clinical:
        return clinical[name]
    if name.startswith("acute_centroid_"):
        return f"Acute lesion centroid ({name.split('_')[2]})"
    if name.startswith("pca"):
        index = name.removeprefix("pca")
        return f"DINOv2 PC {int(index)+1}" if index.isdigit() else f"DINOv2 {index}"
    ratio = re.fullmatch(r"(adc|trace)_core_to_(brain|peri)_p50_ratio", name)
    if ratio:
        modality, region = ratio.groups()
        return f"{modality.upper()} core / {'shell' if region == 'peri' else 'brain'} median"
    rad = re.fullmatch(r"(adc|trace)_(core|peri5mm)_original_([^_]+)_(.+)", name)
    if rad:
        modality, region, _, measure = rad.groups()
        readable = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", measure).lower()
        return f"{modality.upper()} {'core' if region == 'core' else 'shell'} · {readable}"
    return {"sex_F": "Female sex indicator", "sex_M": "Male sex indicator"}.get(name, name.replace("_", " "))


def wrapped(name, width=36):
    return textwrap.fill(pretty(name), width=width, break_long_words=False)


def waterfall(ax, case, label, letter):
    panel(ax, letter, f"{label} · mRS {case['observed_mrs']} · risk {case['probability']:.2f}")
    shap = np.asarray(case["shap"])
    top = np.argsort(-abs(shap), kind="stable")[:5]
    contributions = np.r_[shap[top], shap.sum()-shap[top].sum()]
    base = case["base_log_odds"]
    positions = np.r_[base, base + contributions.cumsum()]
    ticks = np.arange(len(contributions))
    ax.barh(ticks, contributions, left=positions[:-1], height=.62,
            color=[ORANGE if x > 0 else BLUE for x in contributions])
    for i in range(len(ticks)-1):
        ax.plot([positions[i+1]]*2, [i+.31, i+.69], color=MUTED, lw=.7)
    ax.axvline(base, ls=":", color=MUTED, lw=1)
    ax.axvline(positions[-1], ls="--", color=INK, lw=1)
    margin = .07 * np.ptp(positions)
    ax.set_xlim(positions.min() - margin, positions.max() + margin)
    ax.set_yticks(ticks, [wrapped(case["feature_names"][i], 32) for i in top] + ["Other features"])
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.set_ylim(7.1, -.7)
    ax.set_xlabel(f"Calibrated log odds · baseline {base:.2f}, prediction {positions[-1]:.2f}")
    ax.xaxis.grid(alpha=.18)
    gate = ax.inset_axes([.17, .012, .80, .105])
    weights = case["gated_attention_weights"]
    bars = [weights[f"w_{k}"] for k in ("clin", "core", "peri", "dino")]
    gate.barh([0]*4, bars, left=np.r_[0, np.cumsum(bars)[:-1]], color=[BLUE, GREEN, ORANGE, PURPLE])
    for x, value, name in zip(np.cumsum(bars)-np.array(bars)/2, bars, ("Clin", "Core", "Shell", "DINO")):
        gate.text(x, 0, f"{name} {value:.0%}", color="white", fontsize=6, va="center", ha="center",
                  weight="bold")
    gate.set(xlim=(0, 1), ylim=(-.52, .52))
    gate.set_axis_off()


def figure3(y, model):
    explain = read_json(LOCK / "waterfall_cases_3t.json")[model]
    cases = explain["cases"]
    shap = pd.read_parquet(LOCK / "shap_values_3t.parquet")
    shap = shap[shap.model.eq(model)].set_index(KEY).drop(columns=["model", "expected_log_odds"])
    if not shap.index.is_unique or set(shap.index) != set(y.index) or not np.isfinite(shap.to_numpy()).all():
        raise ValueError("SHAP table does not match the locked holdout")
    top = shap.abs().mean().nlargest(15).index
    fig, grid = plt.subplots(2, 2, figsize=(12, 10), height_ratios=(1.16, 1), layout="constrained")
    a, b, c, d = grid.flat
    panel(a, "A", "Early-fusion feature contributions")
    rng = np.random.default_rng(42)
    for j, feature in enumerate(top):
        values = shap[feature].to_numpy()
        a.scatter(values, j+rng.uniform(-.24, .24, len(values)), s=8, alpha=.32,
                  c=np.where(values > 0, ORANGE, BLUE), linewidths=0)
    a.axvline(0, color=MUTED, ls=":", lw=.9)
    a.set_yticks(range(len(top)), [wrapped(feature, 39) for feature in top])
    a.set_ylim(len(top)-.48, -.6)
    a.tick_params(axis="y", length=0, labelsize=7)
    a.set_xlabel("SHAP value (calibrated log odds)")
    panel(b, "B", "SHAP shares and learned attention weights")
    shares = explain["modality_shap_shares"]
    keys = ("ClinGeo", "TRACE Core", "ADC Core", "TRACE Peri-5mm", "ADC Peri-5mm", "DINOv2")
    colors = (BLUE, GREEN, "#4F8062", ORANGE, GOLD, PURPLE)
    numbers = np.array([shares[k] for k in keys])
    numbers /= numbers.sum()
    for left, value, key, color in zip(np.r_[0, numbers.cumsum()[:-1]], numbers, keys, colors):
        b.barh(4.0, value, left=left, color=color, height=.37, label=key)
    attention = pd.read_csv(LOCK / "gated_attention_weights_3t.csv").set_index(KEY).reindex(y.index)
    if attention.isna().any().any() or not np.allclose(attention.sum(axis=1), 1):
        raise ValueError("Attention weights do not match the locked holdout")
    for j, col in enumerate(("w_clin", "w_core", "w_peri", "w_dino")):
        for obs, offset, color in ((0, -.15, BLUE), (1, .15, ORANGE)):
            values = attention.loc[y.eq(obs), col]
            q1, median, q3 = values.quantile([.25, .5, .75])
            b.scatter(values, j+offset+rng.uniform(-.07, .07, len(values)), s=6, alpha=.19, color=color, linewidths=0)
            b.hlines(j+offset, q1, q3, color=color, linewidth=3)
            b.plot(median, j+offset, "o", color=color, markersize=4)
    b.set_yticks([0, 1, 2, 3, 4], ["Clinical geometry", "Core", "5 mm shell + ratios", "DINOv2", "Early fusion\nmean |SHAP|"])
    b.set(xlim=(0, 1), ylim=(-.5, 5.15), xlabel="Share of |SHAP| or learned gate weight")
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper left", ncol=3, columnspacing=.8, handlelength=1)
    b.text(.99, .53, "mRS 0–2", color=BLUE, ha="right", transform=b.transAxes, weight="bold", fontsize=8)
    b.text(.99, .46, "mRS 3–6", color=ORANGE, ha="right", transform=b.transAxes, weight="bold", fontsize=8)
    b.text(.99, .37, "Median and IQR", color=MUTED, ha="right", transform=b.transAxes, fontsize=7)
    waterfall(c, cases["true_positive"], "True positive", "C")
    waterfall(d, cases["true_negative"], "True negative", "D")
    fig.suptitle("3.0T explanations · early-fusion SHAP and secondary gated-attention weights", fontsize=11)
    return fig


def errorbar(ax, entry, y, color, marker, label=None):
    mid, lo, hi = (entry[k] for k in ("estimate", "ci_low", "ci_high"))
    ax.errorbar(mid, y, xerr=[[mid-lo], [hi-mid]], fmt=marker, color=color,
                capsize=2.2, markersize=4.4, label=label)


def figure4(hold, wide, metrics, winners):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.65), width_ratios=(1.1, .96, 1.45), layout="constrained")
    for ax, letter, title in zip((a,b,c), "ABC", ("Across field strengths", "3.0T scanner models", "Ordinal discharge mRS")):
        panel(ax, letter, title)
    audit = read_json(LOCK / "subgroup_and_secondary_audit.json")
    lookup = metrics.set_index(["model", "split"])
    for j, (family, model) in enumerate(winners_sorted(winners)):
        for split, delta, color, marker, label in (
            (DEV, -.15, BLUE, "o", "1.5T nested OOF"),
            (TEST, .15, ORANGE, "s", "3.0T holdout"),
        ):
            row = lookup.loc[(model, split)]
            errorbar(a, {k: row[f"roc_auc_{k}"] for k in ("estimate", "ci_low", "ci_high")},
                     j+delta, color, marker, label if j == 0 else None)
    a.set_yticks(range(len(FAMILIES)), list(FAMILIES.values()))
    a.set_ylim(len(FAMILIES)+.55, -.5)
    a.legend(loc="lower right")
    selected = (STACK, GATED, NIHSS)
    for j, family in enumerate(selected):
        model = winners[family]
        for site, delta, color, marker in (("Achieva", -.13, BLUE, "o"), ("Ingenia Elition X", .13, ORANGE, "s")):
            subgroup = audit[model]["scanner_subgroups"][site]
            errorbar(b, subgroup["metrics"]["roc_auc"], j+delta, color, marker,
                     f"{site} (n={subgroup['n']})" if j == 0 else None)
    b.set_yticks(range(len(selected)), ["Late Stack", "Gated Attention", "NIHSS+ClinGeo"])
    b.set_ylim(3.25, -.45)
    b.legend(loc="lower right")
    for ax in (a, b):
        ax.set(xlim=(.5, 1), xlabel="AUROC [95% CI]")
        ax.xaxis.grid(alpha=.18)
    jitter = np.random.default_rng(42)
    ordinal = hold.mrs_discharge.reindex(wide.index)
    for family, offset, color in ((STACK, -.17, BLUE), (GATED, .17, ORANGE)):
        model = winners[family]
        probs = wide[model]
        vals = [probs[ordinal.eq(i)].to_numpy() for i in range(7)]
        boxes = c.boxplot(vals, positions=np.arange(7)+offset, widths=.22, patch_artist=True, showfliers=False,
                          medianprops={"color": INK}, boxprops={"facecolor": color, "alpha": .34})
        for i, arr in enumerate(vals):
            c.scatter(i+offset+jitter.uniform(-.08, .08, len(arr)), arr, s=7, alpha=.26, color=color, linewidths=0)
        s = audit[model]["ordinal_mrs"]
        boxes["boxes"][0].set_label(f"{FAMILIES[family]}  ρ {s['rho']:.2f}, p {s['p_value']:.1e}")
    c.set(xlim=(-.55, 6.55), ylim=(0, 1.16), xlabel="Discharge mRS", ylabel="Predicted P(mRS 3–6)")
    c.set_xticks(range(7), [str(i) for i in range(7)])
    c.set_yticks(np.linspace(0, 1, 6))
    c.legend(loc="upper left")
    return fig


def winners_sorted(winners):
    return [(family, winners[family]) for family in FAMILIES]


def supplementary(model):
    cases = read_json(LOCK / "waterfall_cases_3t.json")[model]["cases"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    waterfall(a, cases["false_positive"], "False positive", "A")
    waterfall(b, cases["false_negative"], "False negative", "B")
    fig.suptitle("3.0T error examples · early-fusion SHAP with gated-attention inset", fontsize=11)
    return fig


def main(directory=OUT / "figures"):
    setup()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dev, hold, _ = locked_cohort()
    pred = predictions()[TEST]
    y, wide = paired_frame(pred)
    metrics = model_metrics()
    winners = family_winners(metrics)
    figure_args = (
        (figure1, (dev, hold)), (figure2, (y, wide, metrics, winners)), (figure3, (y, winners[EARLY])),
        (figure4, (hold, wide, metrics, winners)), (supplementary, (winners[EARLY],)),
    )
    for name, (builder, args) in zip(NAMES, figure_args, strict=True):
        save(builder(*args), directory, name)
        print(f"Rendered {name} at {DPI} DPI and as vector PDF", flush=True)


if __name__ == "__main__":
    main()
