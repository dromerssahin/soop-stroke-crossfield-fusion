"""Fit SOOP models on 1.5T and evaluate a locked within-cohort 3.0T holdout."""

from argparse import ArgumentParser
from dataclasses import dataclass
import hashlib
from html import escape
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from .build_soop_manifest import PROJECT, RELEASED_SPLITS, PUBLIC_ROLES
from .metrics import bootstrap_metrics, calibration_metrics, decision_curve, delong_roc_test, youden_threshold

SEED = 42
GEOMETRY = ["acute_lesion_vol_ml", "chronic_lesion_vol_ml", "has_chronic_mask", "acute_lesion_components",
            *(f"acute_centroid_{axis}_normalized" for axis in "xyz")]
CLIN = ["age", "sex", "priorstroke", *GEOMETRY]
TARGET = "y_unfavorable_mrs36"
KEY = "participant_id"
DOMAINS = ("clin", "core", "peri", "dino")
NONPRIMARY = {"nihss", "etiology", TARGET, "mrs_discharge", "y_mortality_mrs6", "field_strength", "scanner_model",
              "split_role"}
MANIFEST_SHA = "2185909857dfcb5cd63013c599240aa8c90fa45bc8694d7bac88492c4f2a60e2"
FEATURE_SHA = "f098526cdb6079d1c5052c7e11b999c6b5cfcdd7b5ed25cbca6bd485bb4ecd5f"
EXCLUDED = {"sub-1409", "sub-1416", "sub-1678", "sub-322", "sub-375", "sub-579", "sub-580"}


def require(pred, message):
    if not pred:
        raise ValueError(message)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(images_path, manifest_path):
    require(hash_file(manifest_path) == MANIFEST_SHA, "Locked manifest hash mismatch.")
    # Re-extraction can change the file digest. Verify IDs, split and feature schema instead.
    images = pd.read_parquet(images_path)
    clinical = pd.read_csv(manifest_path, usecols=[KEY, "split_role", "field_strength", "scanner_model",
                                                   "age", "sex", "priorstroke", "nihss", "etiology",
                                                   "mrs_discharge", TARGET])
    require(images.shape == (613, 3471) and images.columns.is_unique, "Unexpected image feature schema.")
    require(set(images).isdisjoint(NONPRIMARY | set(CLIN[:3])), "Clinical columns found in image features.")
    require(all(f[KEY].is_unique and f[KEY].notna().all() for f in (images, clinical)), "Invalid subject IDs.")
    require(set(clinical[KEY]) - set(images[KEY]) == EXCLUDED and set(images[KEY]) <= set(clinical[KEY]),
            "Feature cohort differs from the seven documented exclusions.")
    require(np.isfinite(images.drop(columns=KEY).to_numpy(dtype=float)).all(), "Nonfinite image features.")
    data = images.merge(clinical, on=KEY, how="inner", validate="one_to_one").set_index(KEY).sort_index()
    core = [c for c in images if c.startswith(("trace_core_original_", "adc_core_original_"))]
    peri = [c for c in images if c.startswith(("trace_peri5mm_original_", "adc_peri5mm_original_"))
            or c.endswith("_p50_ratio")]
    dino = [c for c in images if c.startswith("dinov2_")]
    require([sum(c.startswith(prefix) for c in images) for prefix in
             ("trace_core_original_", "adc_core_original_", "trace_peri5mm_original_",
              "adc_peri5mm_original_", "dinov2_")] == [107, 93, 93, 93, 3072], "Wrong block width.")
    require(len(peri) == 190 and len(core) == 200, "Wrong radiomics or ratio width.")
    released = pd.read_csv(PROJECT / "data" / RELEASED_SPLITS[0]).set_index(KEY).sort_index()
    allocation = data[["split_role", "field_strength", "scanner_model"]].copy()
    allocation["split_role"] = allocation["split_role"].map(PUBLIC_ROLES)
    require(allocation.equals(released[allocation.columns]), "Cohort allocation differs from the released IDs.")
    data["age"] = data["age"].replace("89+", "90")
    for col in ("age", "priorstroke", "nihss"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    train = data[data.split_role.eq("train_cv")]
    hold = data[data.split_role.eq("external_holdout_3t")]
    require((len(train), len(hold)) == (469, 144) and train.field_strength.eq(1.5).all()
            and hold.field_strength.eq(3).all() and train.index.intersection(hold.index).empty, "Invalid split.")
    return train, hold, {"clin": CLIN, "core": core, "peri": peri, "rad": core + peri, "dino": dino, "nihss": ["nihss"]}


def labels(frame):
    y = frame[TARGET].to_numpy()
    mrs = frame.mrs_discharge.to_numpy()
    require(np.isin(mrs, np.arange(7)).all() and np.array_equal(y, (mrs >= 3).astype(int)),
            "Outcomes differ from the locked mRS definition.")
    return y.astype(int)


def folds(x, y, n):
    cv = StratifiedGroupKFold(n, shuffle=True, random_state=SEED)
    partitions = list(cv.split(x, y, groups=x.index))
    require(np.array_equal(np.sort(np.concatenate([va for _, va in partitions])), np.arange(len(x))),
            "Grouped validation folds do not partition the patients.")
    for tr, va in partitions:
        require(x.index[tr].intersection(x.index[va]).empty and len(np.unique(y[va])) == 2,
                "Invalid grouped partition.")
    return partitions


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Keep the first column in a deterministic greedy absolute Pearson filter."""

    def fit(self, x, y=None):
        x = np.asarray(x)
        centered = x - x.mean(axis=0)
        norms = np.linalg.norm(centered, axis=0)
        valid = np.flatnonzero(norms > 1e-12)
        normalized = centered[:, valid] / norms[valid]
        corr = np.abs(normalized.T @ normalized)
        kept = []
        for j in range(len(valid)):
            if not np.any(corr[j, kept] > .90):
                kept.append(j)
        self.keep_ = valid[kept] if kept else np.array([0])
        return self

    def transform(self, x):
        return np.asarray(x)[:, self.keep_]

    def get_feature_names_out(self, input_features):
        return np.asarray(input_features)[self.keep_]


class SparseRanker(BaseEstimator, TransformerMixin):
    """Rank inside the fold using L1 logistic weights, with deterministic ties."""

    def __init__(self, k):
        self.k = k

    def fit(self, x, y):
        fit = LogisticRegression(penalty="l1", solver="liblinear", C=.3, random_state=SEED)
        fit.fit(x, y)
        rank = np.argsort(-np.abs(fit.coef_[0]), kind="stable")
        n_nonzero = np.count_nonzero(fit.coef_)
        self.keep_ = np.sort(rank[:min(self.k, n_nonzero or 1)])
        return self

    def transform(self, x):
        return np.asarray(x)[:, self.keep_]

    def get_feature_names_out(self, input_features):
        return np.asarray(input_features)[self.keep_]


@dataclass(frozen=True)
class Spec:
    family: str
    blocks: tuple
    algorithm: str

    @property
    def name(self):
        return f"{self.family}__{self.algorithm}"


CLASSIC = ("ElasticNet-LR", "LightGBM", "XGBoost", "CatBoost")
STACK = "T1_M5_Fusion_Stack"
ATTN = "T1_M6_Fusion_GatedAttn_GPU"
PLUS = "T2_C1_NIHSS_Plus_Fusion"
SPECS = [
    Spec(family, blocks, alg)
    for family, blocks, algs in [
        ("T1_M0_ClinGeo", ("clin",), CLASSIC),
        ("T1_M1_RadCore", ("core",), CLASSIC),
        ("T1_M2_RadCorePeri", ("rad",), CLASSIC),
        ("T1_M3_DINOv2", ("dino",), ("L2-LR", "XGBoost", "ResidualMLP")),
        ("T1_M4_Fusion_Early", ("clin", "rad", "dino"), CLASSIC),
        (STACK, DOMAINS, ("Stack-L2-LR",)),
        (ATTN, DOMAINS, ("GatedAttn",)),
        ("T2_C0_NIHSS_ClinGeo", ("nihss", "clin"), CLASSIC),
        (PLUS, ("nihss",), ("NIHSS-ImagingScore-L2-LR",)),
    ] for alg in algs
]


def candidates(spec):
    if spec.algorithm in {"Stack-L2-LR", "NIHSS-ImagingScore-L2-LR"}:
        return [{"level": 0}, {"level": 1}]
    if spec.algorithm == "GatedAttn":
        return [{"level": 0, "pca": 16}, {"level": 1, "pca": 32}]
    if "dino" in spec.blocks:
        return [{"level": i % 2, "pca": pca} for i, pca in enumerate((16, 32, 64))]
    return [{"level": 0}, {"level": 1}]


def preprocessor(spec, columns, params):
    transformers = []
    for key in spec.blocks:
        names = columns[key]
        if key == "clin":
            transformers.append(("sex", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), ["sex"]))
            names = [name for name in names if name != "sex"]
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if key in {"core", "peri", "rad"}:
            steps += [("scale", RobustScaler()), ("corr", CorrelationPruner()),
                      ("select", SparseRanker((12, 24)[params["level"]]))]
        elif key == "dino":
            steps += [("scale", StandardScaler()),
                      ("pca", PCA(n_components=params["pca"], svd_solver="randomized", random_state=SEED))]
        else:
            steps.append(("scale", RobustScaler()))
        transformers.append((key, Pipeline(steps), names))
    return ColumnTransformer(transformers, remainder="drop")


def classifier(algorithm, level):
    if algorithm == "ElasticNet-LR":
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=.5, C=(.1, .7)[level],
                                  max_iter=2500, random_state=SEED, tol=1e-3)
    if algorithm == "L2-LR":
        return LogisticRegression(C=(.1, 1.)[level], solver="liblinear", random_state=SEED)
    if algorithm == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(verbosity=-1, random_state=SEED, n_jobs=1, deterministic=True,
                              force_col_wise=True, n_estimators=85, learning_rate=.045,
                              num_leaves=(5, 11)[level], min_child_samples=18, reg_lambda=2)
    if algorithm == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", n_estimators=85,
                             learning_rate=.045, max_depth=(2, 3)[level], subsample=.9, reg_lambda=3)
    if algorithm == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=85, depth=(3, 5)[level], learning_rate=.045,
                                  thread_count=1, random_seed=SEED, verbose=False, allow_writing_files=False)
    raise ValueError(f"Unknown algorithm {algorithm}")


def scores(p):
    return logit(np.clip(p, 1e-7, 1-1e-7))


def model_probability(model, values):
    return model.predict_proba(values)[:, 1]


class ColumnProbability:
    def __init__(self, pre, model):
        self.pre = pre
        self.model = model

    def predict(self, x):
        return model_probability(self.model, self.pre.transform(x))


class TorchProbability:
    def __init__(self, pre, net, device, slices):
        self.pre, self.net, self.device, self.slices = pre, net, device, slices

    def _outputs(self, x):
        import torch
        z = torch.as_tensor(self.pre.transform(x), dtype=torch.float32, device=self.device)
        self.net.eval()
        with torch.inference_mode():
            logits, weights = self.net(z)
        return logits.sigmoid().cpu().numpy(), None if weights is None else weights.cpu().numpy()

    def predict(self, x):
        return self._outputs(x)[0]

    def attention(self, x):
        return self._outputs(x)[1]


def torch_fit(spec, columns, params, x, y, device, epochs=None, validation=None):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    pre = preprocessor(spec, columns, params).fit(x, y)
    z = torch.as_tensor(pre.transform(x), dtype=torch.float32, device=device)
    t = torch.as_tensor(y, dtype=torch.float32, device=device)
    slices = []
    for domain in DOMAINS:
        part = pre.output_indices_.get(domain)
        if part is not None and part.stop > part.start:
            start = pre.output_indices_["sex"].start if domain == "clin" else part.start
            slices.append(slice(start, part.stop))
    dropout = (.15, .30)[params["level"]]

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(s.stop - s.start), nn.Linear(s.stop - s.start, 32),
                              nn.GELU(), nn.Dropout(dropout)) for s in slices
            ])
            self.context = nn.MultiheadAttention(32, 4, batch_first=True)
            self.normalization = nn.LayerNorm(32)
            self.gate = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
            self.classifier = nn.Sequential(nn.LayerNorm(32), nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, batch):
            tokens = torch.stack([encode(batch[:, s]) for encode, s in zip(self.encoders, slices)], dim=1)
            attended, _ = self.context(tokens, tokens, tokens, need_weights=False)
            tokens = self.normalization(tokens + attended)
            weights = self.gate(tokens).squeeze(-1).softmax(dim=1)
            return self.classifier((tokens * weights[..., None]).sum(dim=1)).flatten(), weights

    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.front = nn.Linear(z.shape[1], 64)
            self.body = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(64, 64))
            self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

        def forward(self, batch):
            latent = self.front(batch)
            return self.head(latent + self.body(latent)).flatten(), None

    net = (Attention() if spec.algorithm == "GatedAttn" else ResidualMLP()).to(device)
    if spec.algorithm == "GatedAttn":
        require(len(slices) == 4, "Gated attention requires four modality tokens.")
    n_epochs = 32 if epochs is None else epochs
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=32, eta_min=.0002)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_epoch = float("inf"), 1
    if validation is not None:
        vx, vy = validation
        vz = torch.as_tensor(pre.transform(vx), dtype=torch.float32, device=device)
        vt = torch.as_tensor(vy, dtype=torch.float32, device=device)
    for epoch in range(1, n_epochs + 1):
        net.train()
        for batch in torch.randperm(len(t), device=device).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(z[batch])[0], t[batch])
            loss.backward()
            optimizer.step()
        schedule.step()
        if validation is not None:
            net.eval()
            with torch.inference_mode():
                val = float(loss_fn(net(vz)[0], vt))
            if val < best - 1e-4:
                best, best_epoch = val, epoch
            if epoch - best_epoch >= 6:
                break
    return TorchProbability(pre, net, device, slices), best_epoch


@dataclass(frozen=True)
class Recipe:
    spec: Spec
    params: dict
    epochs: int | None = None
    imaging: object = None


EXPERTS = tuple(Recipe(Spec(domain, (domain,), "L2-LR"),
                       {"level": 0, **({"pca": 32} if domain == "dino" else {})})
                for domain in DOMAINS)


class FusionProbability:
    def __init__(self, model, experts, pre=None):
        self.model, self.experts, self.pre = model, experts, pre

    def transform(self, x):
        expert_values = np.column_stack([scores(expert.predict(x)) for expert in self.experts])
        return expert_values if self.pre is None else np.column_stack((self.pre.transform(x), expert_values))

    def predict(self, x):
        return model_probability(self.model, self.transform(x))


def fit_raw(recipe, x, y, columns, device):
    spec, params = recipe.spec, recipe.params
    if spec.algorithm in {"ResidualMLP", "GatedAttn"}:
        model, _ = torch_fit(spec, columns, params, x, y, device, epochs=recipe.epochs)
        return model
    if spec.family in {STACK, PLUS}:
        expert_recipes = EXPERTS if spec.family == STACK else (recipe.imaging,)
        inner = folds(x, y, 3)
        train_scores = np.empty((len(x), len(expert_recipes)))
        for tr, va in inner:
            for j, expert_recipe in enumerate(expert_recipes):
                expert = fit_raw(expert_recipe, x.iloc[tr], y[tr], columns, device)
                train_scores[va, j] = scores(expert.predict(x.iloc[va]))
        pre = None if spec.family == STACK else preprocessor(spec, columns, params).fit(x, y)
        design = train_scores if pre is None else np.column_stack((pre.transform(x), train_scores))
        model = classifier("L2-LR", params["level"]).fit(design, y)
        experts = [fit_raw(expert, x, y, columns, device) for expert in expert_recipes]
        return FusionProbability(model, experts, pre)
    pipe = Pipeline([("pre", preprocessor(spec, columns, params)),
                     ("model", classifier(spec.algorithm, params["level"]))])
    pipe.fit(x, y)
    return ColumnProbability(pipe["pre"], pipe["model"])


class Calibrated:
    def __init__(self, raw, calibrator):
        self.raw, self.calibrator = raw, calibrator

    def predict(self, x):
        return model_probability(self.calibrator, scores(self.raw.predict(x))[:, None])


@dataclass
class Fitted:
    recipe: Recipe
    model: Calibrated
    inner_auc: float
    inner_threshold: float

    def audit(self):
        r = self.recipe
        out = {"inner_auc": self.inner_auc, "inner_threshold": self.inner_threshold, "params": r.params,
               "epochs": r.epochs, "platt_coef": float(self.model.calibrator.coef_[0, 0]),
               "platt_intercept": float(self.model.calibrator.intercept_[0])}
        if r.imaging is not None:
            out["selected_imaging_algorithm"] = r.imaging.spec.name
        if r.spec.family == STACK:
            out["stack_coefficients"] = dict(zip(DOMAINS, self.model.raw.model.coef_[0].tolist()))
            out["stack_intercept"] = float(self.model.raw.model.intercept_[0])
        return out


def tune_fit(spec, x, y, columns, device, imaging=None):
    """Select on inner predictions. Every inner prediction excludes its subject from fitting."""
    partitions = folds(x, y, 3)
    best = None
    for params in candidates(spec):
        inner_p = np.empty(len(x))
        epochs = []
        for tr, va in partitions:
            xi, yi = x.iloc[tr], y[tr]
            picked = None
            if spec.algorithm in {"GatedAttn", "ResidualMLP"}:
                stop_tr, stop_va = folds(xi, yi, 3)[0]
                _, picked = torch_fit(spec, columns, params, xi.iloc[stop_tr], yi[stop_tr], device,
                                      validation=(xi.iloc[stop_va], yi[stop_va]))
                epochs.append(picked)
            raw = fit_raw(Recipe(spec, params, picked, imaging), xi, yi, columns, device)
            inner_p[va] = raw.predict(x.iloc[va])
        auc = float(roc_auc_score(y, inner_p))
        if best is None or auc > best[0]:
            best = auc, inner_p, Recipe(spec, params, int(np.median(epochs)) if epochs else None, imaging)
    auc, inner_p, recipe = best
    logits = scores(inner_p)[:, None]
    platt = LogisticRegression(C=10, solver="lbfgs", random_state=SEED).fit(logits, y)
    threshold = youden_threshold(y, model_probability(platt, logits))
    return Fitted(recipe, Calibrated(fit_raw(recipe, x, y, columns, device), platt), auc, threshold)


def candidate_imaging(spec):
    # All candidate scanners and clinical target fields remain outside the predictor columns.
    return any(spec.family.startswith(f"T1_M{i}_") for i in range(1, 7))


def train_partition(x, y, columns, device, specs):
    models = {}
    for spec in specs:
        imaging = None
        if spec.family == PLUS:
            choices = [m for m in models.values() if candidate_imaging(m.recipe.spec)]
            imaging = max(choices, key=lambda m: m.inner_auc).recipe
        models[spec.name] = tune_fit(spec, x, y, columns, device, imaging)
    return models


def nested_oof(train, y, columns, device, specs, *, tag="real"):
    pred = {s.name: np.empty(len(train)) for s in specs}
    thresholds = {s.name: np.empty(len(train)) for s in specs}
    assignments = np.empty(len(train), dtype=int)
    audit = []
    for i, (tr, va) in enumerate(folds(train, y, 5), start=1):
        start = time.monotonic()
        models = train_partition(train.iloc[tr], y[tr], columns, device, specs)
        assignments[va] = i
        for name, fitted in models.items():
            pred[name][va] = fitted.model.predict(train.iloc[va])
            thresholds[name][va] = fitted.inner_threshold
        audit.append({"fold": i, "train_n": len(tr), "validation_n": len(va),
                      "id_overlap": int(len(train.index[tr].intersection(train.index[va]))),
                      "validation_ids": train.index[va].tolist(),
                      "fits": {name: fit.audit() for name, fit in models.items()}})
        print(f"{tag} fold {i}/5 finished in {time.monotonic()-start:.1f}s", flush=True)
    return pred, thresholds, assignments, audit


def chosen_models(y, oof):
    auc = {name: float(roc_auc_score(y, p)) for name, p in oof.items()}
    families = {}
    for spec in SPECS:
        if spec.name not in auc:
            continue
        best = families.get(spec.family)
        if best is None or auc[spec.name] > auc[best]:
            families[spec.family] = spec.name
    fusion = max((name for family, name in families.items() if "Fusion_" in family and family.startswith("T1_")),
                 key=auc.get)
    track2 = max((name for family, name in families.items() if family.startswith("T2_")), key=auc.get)
    return families, fusion, track2


def pack_predictions(x, y, predictions, thresholds, assignments=None):
    frames = []
    for name, probs in predictions.items():
        threshold = thresholds[name]
        table = pd.DataFrame({KEY: x.index, "model": name, "y_true": y, "probability": probs,
                              "threshold": np.broadcast_to(threshold, len(x)),
                              "predicted": (probs >= threshold).astype(int)})
        if assignments is not None:
            table["outer_fold"] = assignments
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def evaluation(train, hold, y_train, y_hold, oof, hold_probs, oof_thr, thresholds, families, out):
    curves, dca, tables = {}, {}, []
    for split, y, preds, limits in (("1.5T_nested_oof", y_train, oof, oof_thr),
                                   ("3.0T_holdout", y_hold, hold_probs, thresholds)):
        curves[split], dca[split] = {}, {}
        for name, p in preds.items():
            cal = calibration_metrics(y, p)
            curves[split][name] = cal
            dca[split][name] = decision_curve(y, p)
            boot = bootstrap_metrics(y, p, limits[name])
            family, alg = name.split("__", 1)
            row = {"model": name, "family": family, "algorithm": alg, "split": split,
                   "selected_family_winner": families[family] == name, "n": len(y),
                   "threshold": float(limits[name]) if np.ndim(limits[name]) == 0 else None,
                   "calibration_slope": cal["slope"]["estimate"] if cal["slope"] else None,
                   "calibration_intercept": cal["intercept"]["estimate"] if cal["intercept"] else None,
                   "ece": cal["ece"]}
            for metric, stat in boot.items():
                row.update({f"{metric}_{label}": val for label, val in stat.items()})
            tables.append(row)
    pd.DataFrame(tables).to_csv(out / "model_comparison_table.csv", index=False)
    write_json(out / "calibration_curves.json", curves)
    write_json(out / "dca_curves.json", dca)
    return tables, dca


def paired_comparisons(y_train, y_hold, oof, hold_probs, families, fusion, dca, out):
    pairings = [
        ("perilesional_shell", families["T1_M2_RadCorePeri"], families["T1_M1_RadCore"]),
        ("fusion_vs_clinical", fusion, families["T1_M0_ClinGeo"]),
        ("fusion_vs_radiomics", fusion, families["T1_M2_RadCorePeri"]),
        ("fusion_vs_dino", fusion, families["T1_M3_DINOv2"]),
        ("increment_over_NIHSS", families[PLUS], families["T2_C0_NIHSS_ClinGeo"]),
    ]
    pairs, gains = [], {}
    for split, y, preds in (("1.5T_nested_oof", y_train, oof), ("3.0T_holdout", y_hold, hold_probs)):
        for label, a, b in pairings:
            tests = delong_roc_test(y, preds[a], preds[b])
            row = {"comparison": label, "split": split, "model_a": a, "model_b": b, **tests,
                   "delta_brier": float(np.mean((preds[a]-y)**2)-np.mean((preds[b]-y)**2))}
            pairs.append(row)
            if label == "increment_over_NIHSS":
                aa, bb = (dca[split][name] for name in (a, b))
                gains[split] = {"threshold": aa["threshold"],
                                "net_benefit_gain": (np.array(aa["model"])-bb["model"]).tolist()}
    pd.DataFrame(pairs).to_csv(out / "delong_tests.csv", index=False)
    write_json(out / "incremental_dca_gain.json", gains)
    return pairs


def subgroup_and_secondary(hold, y, probabilities, thresholds, out):
    result = {}
    groups = hold.scanner_model.to_numpy()
    require(set(groups) == {"Achieva", "Ingenia Elition X"}, "Unexpected 3.0T scanner mix.")
    ordinal = hold.mrs_discharge.to_numpy()
    for name, p in probabilities.items():
        subgroups = {}
        for site in sorted(set(groups)):
            subset = groups == site
            metrics = bootstrap_metrics(y[subset], p[subset], thresholds[name])
            subgroups[site] = {"n": int(subset.sum()), "events": int(y[subset].sum()), "metrics": metrics}
        rho, rho_p = spearmanr(p, ordinal)
        mortality = ordinal == 6
        result[name] = {
            "scanner_subgroups": subgroups,
            "ordinal_mrs": {"rho": float(rho) if np.isfinite(rho) else None,
                            "p_value": float(rho_p) if np.isfinite(rho_p) else None},
            "mortality_auc": float(roc_auc_score(mortality, p)),
            "mortality_events": int(mortality.sum()),
        }
    write_json(out / "subgroup_and_secondary_audit.json", result)
    return result


def modality(feature):
    name = feature.rsplit("__", 1)[-1]
    for prefix, group in (("trace_core_original_", "TRACE Core"), ("adc_core_original_", "ADC Core"),
                          ("trace_peri5mm_original_", "TRACE Peri-5mm"), ("adc_peri5mm_original_", "ADC Peri-5mm"),
                          ("trace_core_to_", "TRACE Peri-5mm"), ("adc_core_to_", "ADC Peri-5mm"),
                          ("pca", "DINOv2")):
        if name.startswith(prefix):
            return group
    if name == "nihss":
        return "NIHSS"
    if feature == "imaging_fusion_logit":
        return "Imaging fusion score"
    return "ClinGeo"


def shap_explanation(fit, train, hold):
    import shap

    raw = fit.model.raw
    background = train.sample(n=40, random_state=SEED)
    if isinstance(raw, FusionProbability):
        names = ["nihss", "imaging_fusion_logit"]
        values, ref = raw.transform(hold), raw.transform(background)
    else:
        names = list(raw.pre.get_feature_names_out())
        values, ref = raw.pre.transform(hold), raw.pre.transform(background)
    coef = float(fit.model.calibrator.coef_[0, 0])
    intercept = float(fit.model.calibrator.intercept_[0])
    if isinstance(raw, FusionProbability):
        def target(matrix):
            return intercept + coef * scores(model_probability(raw.model, matrix))

        explainer = shap.KernelExplainer(target, ref)
        phi = explainer.shap_values(values, nsamples=4, silent=True, l1_reg=0.)
        base = float(explainer.expected_value)
        method = "KernelExplainer (two cross-fitted meta-inputs)"
    else:
        if isinstance(raw.model, LogisticRegression):
            explainer = shap.LinearExplainer(raw.model, ref)
            method = "LinearExplainer"
        else:
            explainer = shap.TreeExplainer(raw.model, model_output="raw")
            method = "TreeExplainer"
        result = explainer(values, check_additivity=False) if method == "TreeExplainer" else explainer(values)
        phi = result.values
        base = np.ravel(result.base_values)
        if phi.ndim == 3:
            phi = phi[..., 1]
            base = np.asarray(result.base_values)[..., 1].ravel()
        require(np.allclose(base, base[0]), "Varying SHAP baselines.")
        base, phi = float(base[0]) * coef + intercept, phi * coef
    require(phi.shape == values.shape and np.isfinite(phi).all(), "Invalid SHAP matrix.")
    raw_logits = intercept + coef * scores(raw.predict(hold))
    require(np.allclose(base + phi.sum(axis=1), raw_logits, atol=2e-4, rtol=1e-4),
            f"{method} attributions failed calibrated log-odds additivity.")
    return names, values, phi, base, method


def grouped_attribution(fit, train, hold, columns):
    """Exact modality Shapley values at a fixed training-only median/mode reference."""
    raw_names = [*columns["clin"], *columns["rad"], *columns["dino"], "nihss"]
    data = hold[raw_names]
    groups = {}
    for name in raw_names:
        group = "DINOv2" if name.startswith("dinov2_") else modality(name)
        groups.setdefault(group, []).append(name)
    reference = {name: train[name].dropna().mode().iloc[0] if name == "sex" else float(train[name].median())
                 for name in raw_names}
    group_keys = list(groups)
    quantity = len(group_keys)
    coef = float(fit.model.calibrator.coef_[0, 0])
    intercept = float(fit.model.calibrator.intercept_[0])
    cache = {}
    for size in range(quantity + 1):
        for indexes in combinations(range(quantity), size):
            included = frozenset(indexes)
            perturbed = data.assign(**{name: reference[name] for i, key in enumerate(group_keys)
                                       if i not in included for name in groups[key]})
            cache[included] = intercept + coef * scores(fit.model.raw.predict(perturbed))
    phi = np.zeros((len(hold), quantity))
    for before, score in cache.items():
        size = len(before)
        if size == quantity:
            continue
        weight = 1 / (quantity * math.comb(quantity - 1, size))
        for i in range(quantity):
            if i not in before:
                phi[:, i] += weight * (cache[before | {i}] - score)
    require(np.allclose(phi.sum(axis=1), cache[frozenset(range(quantity))] - cache[frozenset()]),
            "Grouped Shapley values do not add up.")
    return group_keys, phi


def render_waterfall(path, case):
    """Render saved, additive SHAP values with space for long radiomics labels."""
    phi = np.asarray(case["shap"])
    top = np.argsort(-np.abs(phi), kind="stable")[:11]
    rows = [(case["feature_names"][i].split("__", 1)[-1],
             float(phi[i]), f'{case["feature_values"][i]:.3g}') for i in top]
    if len(top) < len(phi):
        rows.append((f"{len(phi) - len(top)} other features", float(phi.sum() - phi[top].sum()), ""))
    base = case["base_log_odds"]
    end = base + float(phi.sum())
    starts = end - np.r_[0., np.cumsum([value for _, value, _ in rows])]
    left, right = min(starts), max(starts)
    pad = max((right-left)*.22, .08)
    height = 148 + 42 * len(rows)

    def project(x):
        return 580 + 560 * (x - left + pad) / (right - left + 2 * pad)

    def label(x, y, text, *, size=14, color="#1c2833", anchor="start"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                f'text-anchor="{anchor}">{escape(text)}</text>')

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="{height}" viewBox="0 0 1180 {height}" '
        'font-family="DejaVu Sans, sans-serif" role="img">',
        '<rect width="100%" height="100%" fill="white"/>',
        label(25, 30, "SHAP waterfall", size=22),
        label(25, 54, f'Observed discharge mRS {case["observed_mrs"]}  ·  '
                      f'Predicted mRS 3–6 probability {case["probability"]:.3f}  ·  '
                      f'Frozen threshold {case["threshold"]:.3f}'),
        label(25, 82, "Fold-preprocessed feature (transformed value)", color="#415667"),
        label(580, 82, "Contribution to calibrated log odds", color="#415667"),
    ]
    for i, (name, value, transformed) in enumerate(rows):
        y = 107 + 42*i
        x0, x1 = project(starts[i+1]), project(starts[i])
        color = "#a93b53" if value >= 0 else "#207084"
        description = f"{name} ({transformed})" if transformed else name
        # Wrap long radiomics names to fit the label area.
        elements.append(label(25, y, description[:67], size=13))
        if len(description) > 67:
            elements.append(label(25, y+15, description[67:], size=13))
        elements.append(f'<line x1="{x0:.1f}" y1="{y-8}" x2="{x0:.1f}" y2="{y+34}" '
                        'stroke="#b2bac0" stroke-dasharray="3 4"/>')
        elements.append(f'<rect x="{min(x0, x1):.1f}" y="{y-12}" width="{abs(x1-x0):.1f}" '
                        f'height="14" rx="2" fill="{color}"/>')
        elements.append(label(x1 + (7 if value >= 0 else -7), y-1, f"{value:+.3f}",
                              size=12, color=color, anchor="start" if value >= 0 else "end"))
    elements.append(label(25, height-18, f"Baseline {base:.3f}  •  Predicted log odds {end:.3f}"))
    path.write_text("\n".join([*elements, "</svg>"]) + "\n", encoding="utf-8")


def explain_models(names, fitted, train, hold, y, probabilities, thresholds, attn, columns, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global_rows, shap_tables, grouped_tables, explanations = [], [], [], {}
    for name in names:
        fit = fitted[name]
        feature_names, values, phi, base, method = shap_explanation(fit, train, hold)
        absolute = np.mean(np.abs(phi), axis=0)
        order = np.argsort(-absolute, kind="stable")
        top = [int(idx) for idx in order[:25]]
        if isinstance(fit.model.raw, FusionProbability):
            group_names, grouped = grouped_attribution(fit, train, hold, columns)
            importance = dict(zip(group_names, np.mean(np.abs(grouped), axis=0).tolist()))
            group_desc = "Exact modality Shapley using 1.5T feature medians and sex mode as one reference."
        else:
            importance = {}
            group_names = list(dict.fromkeys(modality(f) for f in feature_names))
            grouped = np.column_stack([phi[:, [modality(f) == group for f in feature_names]].sum(axis=1)
                                       for group in group_names])
            for f, val in zip(feature_names, absolute):
                key = modality(f)
                importance[key] = importance.get(key, 0.) + float(val)
            group_desc = "Sum of mean absolute per-feature SHAP within each group."
        total = sum(importance.values())
        shares = {key: (val / total if total else 0.) for key, val in importance.items()}
        for rank, idx in enumerate(top, 1):
            global_rows.append({"model": name, "rank": rank, "feature": feature_names[idx],
                                "group": modality(feature_names[idx]), "mean_abs_shap": float(absolute[idx])})
        tbl = pd.DataFrame(phi, columns=feature_names)
        tbl.insert(0, "model", name)
        tbl.insert(0, KEY, hold.index)
        tbl.insert(2, "expected_log_odds", base)
        shap_tables.append(tbl)
        group_table = pd.DataFrame(grouped, columns=group_names).assign(model=name, participant_id=hold.index)
        grouped_tables.append(group_table)
        figure, ax = plt.subplots(figsize=(9, max(4, .29 * len(top))))
        ax.barh([feature_names[i] for i in top[::-1]], absolute[top[::-1]])
        ax.set_xlabel("Mean |SHAP| in calibrated log odds")
        figure.tight_layout()
        figure.savefig(out / f"shap_global_{name}.png", dpi=160)
        plt.close(figure)

        p = probabilities[name]
        predicted = p >= thresholds[name]
        cases = {}
        for kind, mask, descending in (
            ("true_positive", (y == 1) & predicted, True),
            ("true_negative", (y == 0) & ~predicted, False),
            ("false_positive", (y == 0) & predicted, True),
            ("false_negative", (y == 1) & ~predicted, False),
        ):
            where = np.flatnonzero(mask)
            if not where.size:
                cases[kind] = {"available": False}
                continue
            j = int(where[np.argmax(p[where]) if descending else np.argmin(p[where])])
            pid = hold.index[j]
            cases[kind] = {
                "available": True, KEY: pid, "observed_mrs": int(hold.mrs_discharge.iloc[j]),
                "probability": float(p[j]), "threshold": float(thresholds[name]),
                "base_log_odds": float(base), "feature_names": feature_names,
                "feature_values": values[j].tolist(), "shap": phi[j].tolist(),
                "gated_attention_weights": {f"w_{key}": float(attn.loc[pid, f"w_{key}"]) for key in DOMAINS},
            }
            render_waterfall(out / f"waterfall_{name}_{kind}.svg", cases[kind])
        explanations[name] = {"method": method, "scale": "calibrated log odds", "cases": cases,
                              "modality_shap_shares": shares, "modality_share_method": group_desc}
    pd.DataFrame(global_rows).to_csv(out / "shap_global_importance.csv", index=False)
    for frames, filename in [(shap_tables, "shap_values_3t.parquet"),
                             (grouped_tables, "shap_group_values_3t.parquet")]:
        joined = pd.concat(frames, ignore_index=True).fillna(0.)
        joined.to_parquet(out / filename, index=False)
    write_json(out / "waterfall_cases_3t.json", explanations)
    return explanations


def plot_evaluation(out, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    calibration = json.loads((out / "calibration_curves.json").read_text())
    dca = json.loads((out / "dca_curves.json").read_text())
    for split in calibration:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot([0, 1], [0, 1], "k:")
        sample = dca[split][models[0]]
        axes[1].plot(sample["threshold"], sample["treat_all"], "--", label="Treat all")
        axes[1].plot(sample["threshold"], sample["treat_none"], ":", label="Treat none")
        for name in models:
            points = [p for p in calibration[split][name]["bins"] if p["n"]]
            axes[0].plot([p["mean_probability"] for p in points], [p["observed_fraction"] for p in points],
                         marker=".", label=name.split("__")[0])
            curve = dca[split][name]
            axes[1].plot(curve["threshold"], curve["model"], label=name.split("__")[0])
        axes[0].set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Calibration")
        axes[1].set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curves")
        axes[1].set_ylim(bottom=-.15)
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"calibration_and_dca_{split}.png", dpi=160)
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    import torch
    require(torch.cuda.is_available(), "This modeling run requires CUDA.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device = "cuda"
    train, hold, columns = load_inputs(args.images, args.manifest)
    y = labels(train)
    require(set(sum((columns[key] for key in DOMAINS), [])).isdisjoint(NONPRIMARY),
            "Primary predictors include restricted clinical data.")
    oof, oof_thr, assignments, folds_audit = nested_oof(train, y, columns, device, SPECS)
    families, best_fusion, best_t2 = chosen_models(y, oof)
    early = families["T1_M4_Fusion_Early"]
    attention = families[ATTN]
    train_only_winners = {"by_family": families, "best_fusion": best_fusion, "xai_track_1": early, "best_track_2": best_t2}
    fitted = train_partition(train, y, columns, device, SPECS)
    frozen = {name: youden_threshold(y, p) for name, p in oof.items()}
    # Repeat the complete primary fusion algorithm with independently shuffled 1.5T targets.
    perm_spec = next(spec for spec in SPECS if spec.name == best_fusion)
    shuffled = np.random.default_rng(SEED).permutation(y)
    perm_oof, _, _, perm_folds = nested_oof(train, shuffled, columns, device, [perm_spec], tag="permutation")
    perm_fit = tune_fit(perm_spec, train, shuffled, columns, device)
    audit = {
        "status": "frozen_training_models", "seed": SEED, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "phase2_inputs": {"feature_sha256": hash_file(args.images), "manifest_sha256": hash_file(args.manifest)},
        "split_counts": {"1.5T": len(train), "3.0T": len(hold)}, "id_overlap": 0,
        "holdout_scope": "Within-SOOP 3.0T scanner-domain holdout.",
        "prediction_time": "Primary excludes NIHSS, etiology, scanner and outcome fields.",
        "age_policy": "OpenNeuro's 89+ age category is encoded at its lower bound of 90.",
        "training_missingness": {name: int(train[name].isna().sum()) for name in (*CLIN, "nihss", "etiology")},
        "columns_by_block": columns, "outer_folds": folds_audit, "permutation_folds": perm_folds,
        "training_only_selection": train_only_winners, "final_training_fits": {n: f.audit() for n,f in fitted.items()},
        "holdout_frozen_thresholds": frozen,
        "threshold_policy": "Nested OOF classifications use outer-training inner-OOF Youden thresholds. "
                            "Final holdout thresholds are fit on 1.5T pooled nested OOF predictions.",
        "inference_scope": "DeLong and bootstrap condition on fitted predictions. OOF comparisons and "
                           "algorithm selection summaries are exploratory. P values are unadjusted.",
    }
    write_json(out / "phase3_summary_audit.json", audit)
    print("Models, permutation model and thresholds frozen. Starting 3.0T evaluation.", flush=True)
    yh = labels(hold)
    hp = {name: fit.model.predict(hold) for name, fit in fitted.items()}
    pack_predictions(train, y, oof, oof_thr, assignments).to_parquet(out / "oof_predictions_15t.parquet", index=False)
    pack_predictions(hold, yh, hp, frozen).to_parquet(out / "holdout_predictions_3t.parquet", index=False)
    weights = fitted[attention].model.raw.attention(hold)
    require(weights.shape == (144, 4) and np.isfinite(weights).all() and
            np.allclose(weights.sum(axis=1), 1, atol=1e-6), "Invalid attention weights.")
    attn = pd.DataFrame(weights, columns=[f"w_{key}" for key in DOMAINS], index=hold.index)
    attn.to_csv(out / "gated_attention_weights_3t.csv")
    perm_hp = perm_fit.model.predict(hold)
    po = float(roc_auc_score(shuffled, perm_oof[best_fusion]))
    ph = float(roc_auc_score(yh, perm_hp))
    pd.DataFrame({KEY: [*train.index, *hold.index], "split": ["1.5T"] * len(train) + ["3.0T"] * len(hold),
                  "y_evaluated": np.concatenate((shuffled, yh)),
                  "probability": np.concatenate((perm_oof[best_fusion], perm_hp))}).to_parquet(
                      out / "permutation_predictions.parquet", index=False)
    tables, dca = evaluation(train, hold, y, yh, oof, hp, oof_thr, frozen, families, out)
    paired_comparisons(y, yh, oof, hp, families, best_fusion, dca, out)
    secondary = subgroup_and_secondary(hold, yh, hp, frozen, out)
    alarms = [{"model": row["model"], "split": row["split"], "auc": row["roc_auc_estimate"]}
              for row in tables if row["roc_auc_estimate"] > .96]
    for name, row in secondary.items():
        for scanner, subgroup in row["scanner_subgroups"].items():
            auc = subgroup["metrics"]["roc_auc"]["estimate"]
            if auc > .96:
                alarms.append({"model": name, "split": f"3.0T {scanner}", "auc": auc})
        if row["mortality_auc"] > .96:
            alarms.append({"model": name, "split": "3.0T mortality", "auc": row["mortality_auc"]})
    audit.update(
        status="evaluation_complete_xai_pending", holdout_etiology_missing=int(hold.etiology.isna().sum()),
        permutation={"pipeline": best_fusion, "oof_auc": po, "holdout_auc": ph,
                     "holdout_target": "observed untouched outcomes", "pass": .42 <= po <= .58 and .42 <= ph <= .58},
        LEAKAGE_ALARM=bool(alarms), alarm_triggering_results=alarms,
        attention_mean={name: float(val) for name, val in attn.mean().items()},
    )
    if alarms:
        audit["automatic_leakage_review"] = {
            "train_holdout_id_overlap": int(len(train.index.intersection(hold.index))),
            "outcomes_consistent_with_mrs_definition": True,
            "restricted_primary_feature_names": sorted(set(sum((columns[k] for k in DOMAINS), [])) & NONPRIMARY),
            "outer_patient_overlap": [row["id_overlap"] for row in folds_audit],
            "requires_source_provenance_review": True,
        }
    write_json(out / "phase3_summary_audit.json", audit)
    print(f"Evaluation exported. Permutation AUC 1.5T={po:.3f} 3.0T={ph:.3f}; LEAKAGE_ALARM={bool(alarms)}",
          flush=True)
    explanations = explain_models([early, best_t2], fitted, train, hold, yh, hp, frozen, attn, columns, out)
    plot_evaluation(out, list(dict.fromkeys([best_fusion, families["T1_M0_ClinGeo"], best_t2, families["T2_C0_NIHSS_ClinGeo"]])))
    audit["xai"] = {name: {key: val for key, val in result.items() if key != "cases"}
                    for name, result in explanations.items()}
    audit["status"] = "complete"
    audit["modeling_seconds"] = time.monotonic() - start
    write_json(out / "phase3_summary_audit.json", audit)
    print("=== PHASE_3_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
