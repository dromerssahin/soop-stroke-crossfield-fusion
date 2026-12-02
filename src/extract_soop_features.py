"""Stream SOOP cases in isolated CPU workers and encode crops in the parent.

Run with Python 3.11 in Colab. See requirements.txt for runtime dependencies.
Keep the output directory on persistent storage if the runtime may disconnect.
"""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import re
import resource
from statistics import mean, median
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event, Thread
import time
from urllib.parse import urlparse

import nibabel as nib
from nibabel.processing import resample_from_to
from nibabel.spaces import vox2out_vox
import numpy as np
import requests
from scipy import ndimage as ndi

ASSETS = ("trace", "adc", "acute_mask", "chronic_mask")
ROLES = ("train_cv", "external_holdout_3t")
MODEL = "vit_base_patch14_dinov2.lvd142m"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pyradiomics_params_original.yaml"
DISK_CAP = 900_000_000
VOXEL_CAP = 24_000_000
CHECKPOINT_EVERY = 25
SCHEMA_VERSION = 2
DEFAULT_WORKERS = min(max((os.cpu_count() or 1) - 1, 1), 8)
RETRYABLE_HTTP = {429, 500, 502, 503, 504}
PERCENTILES = (1, 5, 50, 95, 99)
FEATURE_BLOCKS = ("trace_core", "trace_peri5mm", "adc_core", "adc_peri5mm", "dinov2")


class PatientError(Exception):
    def __init__(self, code, message, *, nonfinite_features=0):
        super().__init__(message)
        self.code = code
        self.nonfinite_features = nonfinite_features


@dataclass
class VolumeSet:
    trace: np.ndarray
    adc: np.ndarray
    acute: np.ndarray
    chronic: np.ndarray | None
    affine: np.ndarray


def image_from_file(path, name, qc):
    image = nib.load(path)
    # SOOP stores some scalar MR images as (X, Y, Z, 1). Keep all three
    # spatial axes, including any spatial singleton, and reject multiframe data.
    trailing_singleton = len(image.shape) == 4 and image.shape[-1] == 1
    if (len(image.shape) != 3 and not trailing_singleton
            or any(dim < 1 for dim in image.shape)
            or np.prod(image.shape, dtype=object) > VOXEL_CAP):
        raise PatientError("invalid_volume_shape", f"{name} shape {image.shape} exceeds the supported 3D volume.")
    if image.get_data_dtype().kind not in "buif":
        raise PatientError("invalid_voxel_type", f"{name} has unsupported dtype {image.get_data_dtype()}.")
    units = image.header.get_xyzt_units()[0]
    scale = {"meter": 1_000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}[units]
    if units == "unknown":
        qc.append({"code": "assumed_mm", "asset": name})
    affine = image.affine.copy()
    affine[:3] *= scale
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-9:
        raise PatientError("invalid_affine", f"{name} has an invalid voxel-to-world transform.")
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if trailing_singleton:
        data = data[..., 0]
        qc.append({"code": "squeezed_trailing_singleton", "asset": name, "source_shape": list(image.shape)})
    if not np.isfinite(data).all():
        raise PatientError("nonfinite_input", f"{name} contains NaN or Inf.")
    if name.endswith("_mask"):
        nonzero = data[data != 0]
        if nonzero.size and (nonzero.min() <= 0 or nonzero.min() != nonzero.max()
                             or nonzero.min() != int(nonzero.min())):
            raise PatientError("invalid_mask_labels", f"{name} is not a binary foreground mask.")
        data = (data > 0).astype(np.uint8)
    return nib.Nifti1Image(data, affine)


def same_grid(image, target):
    shape, affine = target
    return image.shape == tuple(shape) and np.allclose(image.affine, affine, rtol=0, atol=1e-4)


def on_grid(image, target, order):
    if same_grid(image, target):
        return np.asarray(image.dataobj)
    return np.asarray(resample_from_to(image, target, order=order, mode="constant", cval=0).dataobj)


def align_volumes(paths, qc):
    trace = image_from_file(paths["trace"], "trace", qc)
    native = (trace.shape, trace.affine)
    target = vox2out_vox(native, voxel_sizes=(1., 1., 1.))
    if np.prod(target[0], dtype=object) > VOXEL_CAP:
        raise PatientError("isotropic_grid_too_large", f"1 mm TRACE grid {target[0]} exceeds the voxel budget.")
    volumes = {"trace": on_grid(trace, target, order=1)}
    for name in ASSETS[1:]:
        if name not in paths:
            continue
        image = image_from_file(paths[name], name, qc)
        if not same_grid(image, native):
            qc.append({"code": "geometry_mismatch_resampled", "asset": name,
                       "shape": list(image.shape), "trace_shape": list(trace.shape),
                       "affine": image.affine.tolist(), "trace_affine": trace.affine.tolist()})
        is_mask = name.endswith("_mask")
        # Map directly onto the 1 mm grid derived from TRACE; this avoids two interpolations.
        volumes[name] = on_grid(image, target, order=0 if is_mask else 1)
        if is_mask:
            volumes[name] = volumes[name].astype(bool)
            if not volumes[name].any():
                qc.append({"code": "empty_mask", "asset": name})
    if not volumes["acute_mask"].any():
        raise PatientError("empty_acute_mask", "The acute lesion mask is empty on the TRACE grid.")
    return VolumeSet(volumes["trace"], volumes["adc"], volumes["acute_mask"], volumes.get("chronic_mask"), target[1])


def brain_foreground(trace):
    positive = trace > 0
    values = trace[positive]
    if not values.size:
        return positive
    low, high = float(values.min()), float(np.quantile(values, .995))
    if low < high:
        hist, edges = np.histogram(np.clip(values, low, high), bins=256, range=(low, high))
        centers = (edges[:-1].astype(np.float64) + edges[1:]) / 2
        cumulative = hist.cumsum()[:-1]
        tail = hist.sum() - cumulative
        moments = (hist * centers).cumsum()
        balance = cumulative * tail
        between = np.divide((moments[-1] * cumulative - moments[:-1] * hist.sum()) ** 2,
                            balance, out=np.zeros_like(centers[:-1]), where=balance > 0)
        positive = trace >= edges[int(between.argmax()) + 1]
    components, count = ndi.label(positive)
    if count > 1:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        positive = components == sizes.argmax()
    return positive


def perilesional_shell(acute, brain_fg, spacing=(1., 1., 1.)):
    if acute.shape != brain_fg.shape:
        raise ValueError("Acute lesion and brain masks must share the same grid.")
    if not acute.any():
        return np.zeros_like(acute, dtype=bool)
    # A bounded ROI gives exactly the same <=5 mm result while capping EDT workspace.
    box = ndi.find_objects(acute.view(np.uint8))[0]
    pad = [int(np.ceil(5 / width)) for width in spacing]
    region = tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, n, p in zip(box, acute.shape, pad))
    local = acute[region]
    out = np.zeros_like(acute, dtype=bool)
    out[region] = (ndi.distance_transform_edt(~local, sampling=spacing) <= 5.) & ~local & brain_fg[region]
    return out


def prune_shell(shell, brain, adc, min_voxels=20):
    threshold = float(np.percentile(adc[brain], 95))
    pruned = shell & (adc <= threshold)
    before, after = int(shell.sum()), int(pruned.sum())
    fallback = after < min_voxels
    return (shell if fallback else pruned), {
        "code": "shell_csf_guard", "csf_prune_fallback": fallback,
        "shell_csf_pruned_fraction": (before - after) / before if before and not fallback else 0.0,
        "candidate_pruned_voxels": before - after, "brain_adc_p95_aligned": threshold,
    }


def relative_contrast(intensities, qc):
    features = {}
    for modality in ("trace", "adc"):
        core = intensities[modality]["core"]["p50"]
        for region in ("brain", "shell"):
            denominator = intensities[modality][region]["p50"]
            name = f"{modality}_core_to_{'peri' if region == 'shell' else region}_p50_ratio"
            if core is None or denominator is None or denominator == 0:
                qc.append({"code": "undefined_relative_contrast", "feature": name})
                features[name] = None
            else:
                features[name] = core / denominator
    return features


def lesion_geometry(volumes):
    acute = volumes.acute
    centroid = np.array(ndi.center_of_mass(acute))
    normalized = centroid / np.maximum(np.array(acute.shape) - 1, 1)
    voxel_ml = float(abs(np.linalg.det(volumes.affine[:3, :3]))) / 1000
    geometry = {
        "acute_lesion_vol_ml": int(acute.sum()) * voxel_ml,
        "chronic_lesion_vol_ml": 0.0 if volumes.chronic is None else int(volumes.chronic.sum()) * voxel_ml,
        "has_chronic_mask": int(volumes.chronic is not None),
        "acute_lesion_components": ndi.label(acute, structure=np.ones((3, 3, 3), dtype=bool))[1],
        **{f"acute_centroid_{axis}_normalized": float(normalized[i]) for i, axis in enumerate("xyz")},
    }
    return geometry, centroid


def scaled_crop_plane(plane, x, y, fov_voxels=96):
    width = fov_voxels
    ix, iy = round(float(x)) - width // 2, round(float(y)) - width // 2
    lx, ux = max(ix, 0), min(ix + width, plane.shape[0])
    ly, uy = max(iy, 0), min(iy + width, plane.shape[1])
    crop = np.zeros((width, width), dtype=np.float32)
    crop[lx - ix:ux - ix, ly - iy:uy - iy] = plane[lx:ux, ly:uy]
    return crop.T


def context_crops(volumes, brain, shell, centroid):
    acute = volumes.acute
    area = np.count_nonzero(acute, axis=(0, 1))
    occupied = np.flatnonzero(area)
    peak = int(area.argmax())
    lo, hi = np.rint(np.quantile(occupied, [.25, .75])).astype(int)
    slices = np.clip([lo, peak - 1, peak, peak + 1, hi], 0, acute.shape[2] - 1)
    context = acute | shell
    channels = []
    for volume in (volumes.trace, volumes.adc):
        samples = volume[brain | acute]
        bounds = np.quantile(samples, [.01, .99])
        channels.append((volume, float(bounds[0]), float(bounds[1])))
    crops = []
    for z in slices:
        planes = []
        for volume, low, high in channels:
            scaled = np.clip((volume[:, :, z] - low) / (high - low), 0, 1) if high > low else np.zeros_like(volume[:, :, z])
            scaled[~(brain[:, :, z] | context[:, :, z])] = 0
            planes.append(scaled_crop_plane(scaled, *centroid[:2]))
        planes.append(scaled_crop_plane(context[:, :, z], *centroid[:2]))
        crops.append([ndi.zoom(plane, 224 / plane.shape[0], order=0 if index == 2 else 1, prefilter=False)
                      for index, plane in enumerate(planes)])
    return np.asarray(crops, dtype=np.float32)


def embedding_features(crops, encode):
    cls, patches = encode(crops)
    expected = (len(crops), 768)
    features = {}
    for name, values in (("cls", cls), ("patch", patches)):
        values = np.asarray(values, dtype=np.float32)
        invalid = int(np.count_nonzero(~np.isfinite(values)))
        if values.shape != expected or invalid:
            raise PatientError("nonfinite_or_invalid_embedding", f"Invalid {name} embedding array {values.shape}.",
                               nonfinite_features=invalid)
        for statistic, array in (("mean", values.mean(axis=0)), ("max", values.max(axis=0))):
            prefix = f"dinov2_{statistic}" if name == "cls" else f"dinov2_patch_{statistic}"
            features.update((f"{prefix}_{i}", float(value)) for i, value in enumerate(array))
    return features


def native_intensity_metrics(paths, volumes, masks):
    result = {}
    for modality in ("trace", "adc"):
        image = image_from_file(paths[modality], modality, [])
        source = np.asarray(image.dataobj)
        native_grid = (image.shape, image.affine)
        result[modality] = {}
        for region, mask in masks.items():
            roi = nib.Nifti1Image(mask.astype(np.uint8), volumes.affine)
            values = source[on_grid(roi, native_grid, order=0).astype(bool)]
            percentiles = np.percentile(values, PERCENTILES) if values.size else [None] * len(PERCENTILES)
            result[modality][region] = {"native_voxels": int(values.size), **{
                f"p{p}": None if value is None else float(value) for p, value in zip(PERCENTILES, percentiles)
            }}
    return result


def prepare_features(paths, radiomics, qc, details):
    prep_start = time.monotonic()
    volumes = align_volumes(paths, qc)
    brain = brain_foreground(volumes.trace)
    if not brain.any():
        raise PatientError("empty_trace_foreground", "No positive TRACE foreground was detected.")
    shell, guard = prune_shell(perilesional_shell(volumes.acute, brain), brain, volumes.adc)
    if not shell.any():
        qc.append({"code": "empty_perilesional_shell"})
    geometry, centroid = lesion_geometry(volumes)
    raw = native_intensity_metrics(paths, volumes, {"brain": brain, "core": volumes.acute, "shell": shell})
    guard.update(native_brain_adc_p95=raw["adc"]["brain"]["p95"], native_shell_adc_p95=raw["adc"]["shell"]["p95"],
                 shell_adc_p95_aligned=float(np.percentile(volumes.adc[shell], 95)) if shell.any() else None)
    qc.append(guard)
    result = {**geometry, "peri5mm_volume_ml": int(shell.sum()) / 1000, **relative_contrast(raw, qc)}
    details.update(acute_mask_voxels=int(volumes.acute.sum()), acute_lesion_vol_ml=geometry["acute_lesion_vol_ml"],
                   perilesional_5mm_shell_voxels=int(shell.sum()),
                   shell_voxels_outside_trace_foreground=int(np.count_nonzero(shell & ~brain)),
                   adc_geometry_resampled=any(e["code"] == "geometry_mismatch_resampled" and e["asset"] == "adc" for e in qc),
                   raw_intensity=raw)
    crops = context_crops(volumes, brain, shell, centroid)
    details["t_preprocess_s"] = time.monotonic() - prep_start
    rad_start = time.monotonic()
    for image_name in ("trace", "adc"):
        image = getattr(volumes, image_name)
        if isinstance(radiomics, Radiomics):
            image = radiomics.prepare(image, volumes.affine)
        for roi_name, roi in (("core", volumes.acute), ("peri5mm", shell)):
            if not roi.any():
                continue
            prefix = f"{image_name}_{roi_name}"
            try:
                values = radiomics(image, roi, volumes.affine, prefix == "trace_core")
            except (ValueError, RuntimeError) as exc:
                qc.append({"code": "radiomics_roi_failed", "block": prefix, "message": str(exc)})
                continue
            for key, value in values.items():
                scalar = float(value)
                if not np.isfinite(scalar):
                    qc.append({"code": "nonfinite_radiomics", "feature": f"{prefix}_{key}"})
                    scalar = None
                result[f"{prefix}_{key}"] = scalar
    details["t_radiomics_s"] = time.monotonic() - rad_start
    return result, crops


def compute_features(paths, encode, radiomics, qc, pilot=None):
    details = {} if pilot is None else pilot
    result, crops = prepare_features(paths, radiomics, qc, details)
    started = time.monotonic()
    result.update(embedding_features(crops, encode))
    details["t_dinov2_s"] = time.monotonic() - started
    return result


class Radiomics:
    def __init__(self, config):
        import SimpleITK as sitk
        from radiomics import featureextractor, imageoperations

        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        self.sitk = sitk
        self.shape = featureextractor.RadiomicsFeatureExtractor(str(config))
        self.texture = featureextractor.RadiomicsFeatureExtractor(str(config))
        self.texture.enabledFeatures.pop("shape", None)
        self.normalization = self.shape.settings.copy()
        self.imageoperations = imageoperations
        if self.normalization["resampledPixelSpacing"] != [1, 1, 1]:
            raise ValueError("PyRadiomics config must match the prealigned 1 mm grid.")
        for extractor in (self.shape, self.texture):
            # Already on the locked grid. In PyRadiomics preCrop is bypassed
            # unless resampling is disabled; keep normalization before this crop.
            extractor.settings.update(resampledPixelSpacing=None, normalize=False, additionalInfo=False)

    def prepare(self, volume, affine):
        image = self.sitk.GetImageFromArray(volume.T)
        # The isotropic NIfTI grid is RAS aligned. SimpleITK physical coordinates are LPS.
        image.SetOrigin(tuple(affine[:3, 3] * [-1., -1., 1.]))
        image.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
        return self.imageoperations.normalizeImage(image, **self.normalization)

    def __call__(self, image, mask, affine, shape):
        roi = self.sitk.GetImageFromArray(mask.T.astype(np.uint8))
        roi.CopyInformation(image)
        extractor = self.shape if shape else self.texture
        return {name: value for name, value in extractor.execute(image, roi).items()
                if not name.startswith("diagnostics_")}


class DinoEncoder:
    def __init__(self, device):
        import timm
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device was detected.")
        torch.set_num_threads(2)
        self.model = timm.create_model(MODEL, pretrained=True, dynamic_img_size=True).eval().to(self.device)
        self.model.requires_grad_(False)
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, crops):
        torch = self.torch
        inputs = (torch.from_numpy(crops).to(self.device) - self.mean) / self.std
        amp = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()
        with torch.inference_mode():
            with amp:
                tokens = self.model.forward_features(inputs).float()
            if self.device.type == "cuda" and not torch.isfinite(tokens).all().item():
                tokens = self.model.forward_features(inputs).float()
            cls = tokens[:, 0, :].cpu().numpy()
            patch_mean = tokens[:, self.model.num_prefix_tokens:, :].mean(dim=1).cpu().numpy()
        return cls, patch_mean

    def peak_gpu_bytes(self):
        if self.device.type != "cuda":
            return 0
        return int(self.torch.cuda.max_memory_allocated(self.device))

    def reset_gpu_peak(self):
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)


def read_manifest(path):
    seen, patients = set(), []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        columns = {"participant_id", "split_role", *(f"{name}_{key}" for name in ASSETS for key in ("url", "bytes"))}
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing manifest columns {sorted(columns - set(reader.fieldnames or []))}.")
        for row in reader:
            pid = row["participant_id"]
            if not re.fullmatch(r"sub-[A-Za-z0-9]+", pid or "") or pid in seen:
                raise ValueError(f"Invalid or duplicate BIDS participant ID {pid!r}.")
            seen.add(pid)
            role = row["split_role"]
            if role == "excluded_unknown_field":
                continue
            if role not in ROLES:
                raise ValueError(f"Unknown split role for {pid}.")
            patients.append(row)
    return patients


def image_inputs(row):
    # This is the entire interface into feature extraction. Outcome fields are absent.
    pid = row["participant_id"]
    root = "/openneuro.org/ds004889"
    dwi = f"{root}/{pid}/dwi/{pid}"
    mask = f"{root}/derivatives/lesion_masks/{pid}/dwi/{pid}_space-TRACE_desc-lesion"
    paths = {
        "trace": f"{dwi}_rec-TRACE_dwi.nii.gz", "adc": f"{dwi}_rec-ADC_dwi.nii.gz",
        "acute_mask": f"{mask}Acute_mask.nii.gz", "chronic_mask": f"{mask}Chronic_mask.nii.gz",
    }
    assets = {}
    for asset, expected_path in paths.items():
        url = row[f"{asset}_url"]
        size = int(row[f"{asset}_bytes"])
        if asset == "chronic_mask" and not url and size == 0:
            continue
        parts = urlparse(url)
        if (parts.scheme, parts.netloc, parts.path) != ("https", "s3.amazonaws.com", expected_path) or parts.query or parts.fragment:
            raise ValueError(f"{pid} has an unexpected S3 URL for {asset}.")
        if size <= 0:
            raise ValueError(f"{pid} has invalid S3 size for {asset}.")
        assets[asset] = (url, size)
    return assets


def select_patients(patients, limit, stratified):
    if not stratified:
        return patients[:limit]
    groups = defaultdict(list)
    for row in patients:
        target = row.get("y_unfavorable_mrs36")
        if target not in {"0", "1"}:
            raise ValueError("Stratified pilot requires binary y_unfavorable_mrs36 labels.")
        groups[row["split_role"], target].append(row)
    target = limit if limit is not None else 12
    if target != 12 or any(len(groups[role, outcome]) < 3 for role in ROLES for outcome in ("0", "1")):
        raise ValueError("The stratified pilot requires exactly 12 slots and at least 3 patients per field/outcome cell.")
    # Prefer the least-represented scanner model across both outcomes in each field.
    counts = defaultdict(int)
    ordered = []
    for _ in range(3):
        for role in ROLES:
            for outcome in ("0", "1"):
                candidates = groups[role, outcome]
                row = min(candidates, key=lambda entry: (
                    counts[role, entry.get("scanner_model", "")],
                    sha256(entry["participant_id"].encode()).digest(),
                ))
                candidates.remove(row)
                counts[role, row.get("scanner_model", "")] += 1
                ordered.append(row)
    return ordered


def download_asset(session, url, size, path):
    for attempt in range(3):
        try:
            with session.get(url, stream=True, allow_redirects=False, timeout=(8, 30)) as response:
                if response.status_code in RETRYABLE_HTTP:
                    raise requests.HTTPError(f"S3 HTTP {response.status_code}")
                if response.status_code != 200:
                    raise PatientError("download_http_error", f"Unexpected S3 HTTP {response.status_code}.")
                length = response.headers.get("Content-Length", "")
                if length.isdecimal() and int(length) != size:
                    raise PatientError("download_size_mismatch", f"Expected {size} bytes, S3 declares {length}.")
                received = 0
                with path.open("wb") as handle:
                    for chunk in response.iter_content(256 * 1024):
                        received += len(chunk)
                        if received > size:
                            raise PatientError("download_size_mismatch", f"S3 streamed more than {size} bytes.")
                        handle.write(chunk)
                if received != size:
                    raise requests.ConnectionError(f"S3 streamed {received} of {size} bytes.")
            return
        except requests.RequestException as exc:
            if attempt == 2:
                raise PatientError("download_failed", str(exc)) from exc
            time.sleep(2 ** attempt)


@contextmanager
def downloaded_assets(session, assets, qc, details):
    started = time.monotonic()
    total = sum(size for _, size in assets.values())
    if total > DISK_CAP:
        raise PatientError("patient_disk_budget", f"Patient requires {total:,} raw bytes.")
    with TemporaryDirectory(prefix="soop-", dir="/tmp") as tmp:
        paths = {}
        for name, (url, size) in assets.items():
            paths[name] = Path(tmp) / f"{name}.nii.gz"
            try:
                download_asset(session, url, size, paths[name])
            except PatientError as exc:
                qc.append({"code": "asset_failed", "asset": name})
                raise exc
        details["t_download_s"] = time.monotonic() - started
        yield paths


def stream_and_extract(session, assets, encode, radiomics, qc, pilot=None):
    details = {} if pilot is None else pilot
    with downloaded_assets(session, assets, qc, details) as paths:
        return compute_features(paths, encode, radiomics, qc, details)


def mark_failure(record, exc):
    record.update(status="failed", error_code=getattr(exc, "code", type(exc).__name__), error=str(exc))
    if isinstance(exc, PatientError) and exc.nonfinite_features:
        record["nonfinite_embedding_values"] = exc.nonfinite_features


CASE_ERRORS = (PatientError, OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError)


def initialize_cpu_worker(config):
    global worker_session, worker_radiomics
    worker_session = requests.Session()
    worker_session.trust_env = False
    worker_radiomics = Radiomics(config)


def prepare_case(pid, assets):
    started = time.monotonic()
    record = {"participant_id": pid, "qc": [], "pilot": {}}
    crops = None
    try:
        with downloaded_assets(worker_session, assets, record["qc"], record["pilot"]) as paths:
            record["features"], crops = prepare_features(paths, worker_radiomics, record["qc"], record["pilot"])
    except CASE_ERRORS as exc:
        mark_failure(record, exc)
    record["wall_seconds"] = time.monotonic() - started
    return record, crops


def parallel_cases(todo, inputs, config, worker_count):
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_cpu_worker, initargs=(config,)) as pool:
        pending_ids = iter(todo)
        active = {pool.submit(prepare_case, pid, inputs[pid]) for pid in islice(pending_ids, worker_count)}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                pid = next(pending_ids, None)
                if pid is not None:
                    active.add(pool.submit(prepare_case, pid, inputs[pid]))


def atomic_json(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def initialize_state(output, config, inputs, device, pilot_fields=None):
    directory = output / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ("numpy", "scipy", "nibabel", "torch", "torchvision", "timm", "SimpleITK", "pyradiomics",
                 "pyarrow", "pandas", "requests", "pyyaml"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    signature = {
        "schema_version": SCHEMA_VERSION, "model": MODEL, "device": device,
        "software_versions": packages,
        "python_version": sys.version.split()[0],
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "config_sha256": sha256(config.read_bytes()).hexdigest(),
        "asset_manifest_sha256": sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    }
    if pilot_fields is not None:
        signature["pilot_fields"] = pilot_fields
    path = output / "extraction_signature.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != signature:
            raise ValueError("Existing checkpoints use different image inputs, configuration, script, or device.")
    else:
        atomic_json(path, signature)
    return directory, signature


def pilot_summary(records, feature_names, field_by_id):
    patients = []
    for record in records:
        info = record.get("pilot", {})
        patient_features = record.get("features", {})
        patients.append({
            "participant_id": record["participant_id"], **field_by_id[record["participant_id"]], **info,
            "status": record["status"], "qc_codes": [e["code"] for e in record["qc"]],
            "error_code": record.get("error_code"), "wall_seconds": record["wall_seconds"],
            "feature_counts": {block: sum(name.startswith(block + "_") for name in patient_features)
                               for block in FEATURE_BLOCKS},
            "nan_inf_count": (sum(e["code"] == "nonfinite_radiomics" for e in record["qc"])
                              + record.get("nonfinite_embedding_values", 0)),
        })
    by_field = {}
    for field in ("1.5", "3.0"):
        group = [patient for patient in patients if patient["field_strength_T"] == field]
        intensity = {}
        for modality in ("trace", "adc"):
            intensity[modality] = {}
            for region in ("brain", "core", "shell"):
                rois = [p["raw_intensity"][modality][region] for p in group if p.get("raw_intensity")]
                present = [roi for roi in rois if roi["native_voxels"]]
                intensity[modality][region] = {
                    "participants": len(present),
                    **{f"p{level}": median(roi[f"p{level}"] for roi in present) if present else None
                       for level in PERCENTILES},
                }
        by_field[field] = {
            "patients": len(group), "successful": sum(p["status"] == "success" for p in group),
            "raw_intensity": intensity,
            "adc_geometry_resampled": sum(p.get("adc_geometry_resampled", False) for p in group),
            "empty_shell_count": sum(p.get("perilesional_5mm_shell_voxels") == 0 for p in group),
            "nan_inf_count": sum(p["nan_inf_count"] for p in group),
            "wall_seconds_median": median(p["wall_seconds"] for p in group) if group else None,
            **{key: max((p.get(key, 0) for p in group), default=0)
               for key in ("peak_gpu_vram_mib", "peak_system_ram_gib")},
            **{key + "_median": median(values) if (values := [p[key] for p in group if key in p]) else None
               for key in ("acute_mask_voxels", "acute_lesion_vol_ml", "perilesional_5mm_shell_voxels")},
            "feature_count_ranges": {block: [min(counts), max(counts)] if (
                counts := [p["feature_counts"][block] for p in group if p["status"] == "success"]
            ) else None for block in FEATURE_BLOCKS},
        }
    return {
        "intensity_summary_method": "Median of patient-level percentiles on original TRACE/ADC grids "
                                    "after NIfTI scale/intercept, before interpolation and normalization. "
                                    "ROI membership mapped back by nearest neighbor.",
        "shell_qc_scope": "TRACE intensity foreground is a tissue proxy. CSF overlap and ADC physical units "
                          "cannot be verified from intensity statistics alone.",
        "patients": patients, "by_field_strength": by_field,
        "feature_dimensions": {block: sum(name.startswith(block + "_") for name in feature_names) for block in FEATURE_BLOCKS},
        "nan_inf_count": sum(p["nan_inf_count"] for p in patients),
    }


def publish(output, completed, signature, peak_gpu_bytes):
    import pandas as pd

    records = [completed[key] for key in sorted(completed)]
    successes = [record for record in records if record["status"] == "success"]
    if successes:
        rows = [dict(participant_id=r["participant_id"], **r["features"]) for r in successes]
        columns = sorted(set().union(*(row.keys() for row in rows)) - {"participant_id"})
        frame = pd.DataFrame(rows, columns=["participant_id", *columns])

    elapsed = [r["wall_seconds"] for r in records]
    qc = [event for r in records for event in r["qc"]]
    field_by_id = signature.get("pilot_fields")
    pilot_mode = signature.get("pilot_mode", field_by_id is not None)
    previous = output / ("phase2_pilot_audit.json" if pilot_mode else "phase2_extraction_audit.json")
    peak_ram_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux KiB
    if previous.exists():
        previous_report = json.loads(previous.read_text(encoding="utf-8"))
        peak_gpu_bytes = max(peak_gpu_bytes, previous_report["peak_gpu_vram_bytes"])
        peak_ram_bytes = max(peak_ram_bytes, previous_report.get("peak_process_ram_bytes", 0))
    report = {
        **signature,
        "processed": len(records), "successful": len(successes), "failed": len(records) - len(successes),
        "zero_acute_mask_count": sum(r.get("error_code") == "empty_acute_mask" for r in records),
        "empty_chronic_mask_count": sum(e["code"] == "empty_mask" and e.get("asset") == "chronic_mask" for e in qc),
        "nonfinite_feature_count_replaced_with_null": sum(e["code"] == "nonfinite_radiomics" for e in qc),
        "nonfinite_embedding_failures": sum(r.get("error_code") == "nonfinite_or_invalid_embedding" for r in records),
        "radiomics_roi_failures": sum(e["code"] == "radiomics_roi_failed" for e in qc),
        "null_feature_cells": int(frame[columns].isna().sum().sum()) if successes else 0,
        "any_nan_or_inf_in_saved_non_null_values": any(
            not np.isfinite(value) for r in successes for value in r["features"].values() if value is not None
        ),
        "median_wall_seconds_per_patient": median(elapsed) if elapsed else None,
        "wall_seconds_by_patient": {r["participant_id"]: r["wall_seconds"] for r in records},
        "peak_gpu_vram_bytes": peak_gpu_bytes,
        "peak_process_ram_bytes": peak_ram_bytes,
    }
    if field_by_id is not None:
        report.update(pilot_summary(records, columns if successes else (), field_by_id))
        report["peak_gpu_vram_mib"] = peak_gpu_bytes / 2**20
        report["peak_system_ram_gib"] = max((p.get("peak_system_ram_gib", 0) for p in report["patients"]), default=0)
        report["mean_wall_seconds_per_patient"] = sum(elapsed) / len(elapsed) if elapsed else None
    stage_names = ("t_download_s", "t_preprocess_s", "t_radiomics_s", "t_dinov2_s", "t_total_s")
    report["stage_timing"] = {
        name: {"mean": mean(values), "median": median(values), "n": len(values)}
        for name in stage_names if (values := [r["pilot"][name] for r in successes if name in r.get("pilot", {})])
    }
    guards = [e for e in qc if e["code"] == "shell_csf_guard"]
    report["csf_guard"] = {
        "evaluated": len(guards), "fallback_count": sum(e["csf_prune_fallback"] for e in guards),
        "median_pruned_fraction": median(e["shell_csf_pruned_fraction"] for e in guards) if guards else None,
        "native_p95_above_brain_count": sum(p95 > e["native_brain_adc_p95"] for e in guards
                                           if (p95 := e["native_shell_adc_p95"]) is not None
                                           and e["native_brain_adc_p95"] is not None),
        "aligned_p95_above_brain_count": sum(p95 > e["brain_adc_p95_aligned"] for e in guards
                                            if (p95 := e["shell_adc_p95_aligned"]) is not None),
    }
    atomic_json(previous, report)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as qc_file:
        qc_path = Path(qc_file.name)
        for record in records:
            pid = record["participant_id"]
            events = [{"participant_id": pid, **e} for e in record["qc"]]
            if info := record.get("pilot"):
                events.append({"participant_id": pid, "code": "stage_timing",
                               **{name: info[name] for name in stage_names if name in info}})
            if record["status"] == "failed":
                events.append({"participant_id": pid, "code": record["error_code"], "message": record["error"]})
            qc_file.writelines(json.dumps(event) + "\n" for event in events)
    qc_path.replace(output / "qc_log.jsonl")
    if successes:
        # The audit describes extracted data and remains available if export fails.
        with NamedTemporaryFile(suffix=".parquet", dir=output, delete=False) as handle:
            path = Path(handle.name)
        try:
            frame.to_parquet(path, engine="pyarrow", index=False)
            path.replace(output / "soop_image_features.parquet")
        finally:
            path.unlink(missing_ok=True)


def monitor_system_ram(stop, samples):
    while True:
        with open("/proc/meminfo", encoding="ascii") as source:
            readings = {}
            for line in source:
                key, value = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable"}:
                    readings[key] = int(value.split()[0])
                if len(readings) == 2:
                    break
        samples[0] = max(samples[0], (readings["MemTotal"] - readings["MemAvailable"]) / 2**20)
        if stop.wait(.2):
            return


def serial_cases(todo, inputs, encode, radiomics):
    with requests.Session() as session:
        session.trust_env = False
        for pid in todo:
            started = time.monotonic()
            record = {"participant_id": pid, "qc": [], "pilot": {}}
            try:
                result = stream_and_extract(session, inputs[pid], encode, radiomics, record["qc"], record["pilot"])
                record.update(status="success", features=result)
            except CASE_ERRORS as exc:
                mark_failure(record, exc)
            record["wall_seconds"] = time.monotonic() - started
            yield record, None


def selected_ids(patients, limit, stratified, output, resume):
    if stratified or limit is None or not resume:
        return select_patients(patients, limit, stratified)
    # The gate contributes to the cumulative shard limit. Preserve its IDs even
    # when they fall outside the first N ordered IDs of the original manifest.
    checkpointed = {p.stem for p in (output / "checkpoints").glob("sub-*.json")}
    ordered = [r for r in patients if r["participant_id"] in checkpointed]
    if len(ordered) > limit:
        raise ValueError("Requested limit is smaller than the existing checkpoint set.")
    ordered.extend(r for r in patients if r["participant_id"] not in checkpointed)
    return ordered[:limit]


def run_extraction(patients, inputs, output, config, device, make_encoder=DinoEncoder, make_radiomics=Radiomics,
                   pilot_fields=None, *, pilot_mode=False, workers=1, resume=False):
    directory, signature = initialize_state(output, config, inputs, device, pilot_fields)
    signature = {**signature, "pilot_mode": pilot_mode, "workers": workers}
    completed = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in directory.glob("sub-*.json")}
    if completed and not resume:
        raise ValueError("Existing checkpoints found. Use --resume to continue.")
    todo = [row["participant_id"] for row in patients
            if completed.get(row["participant_id"], {}).get("status") != "success"]
    signature["skipped_existing"] = len(patients) - len(todo)
    if not todo:
        publish(output, completed, signature, 0)
        return completed
    encode = make_encoder(device)
    records = (serial_cases(todo, inputs, encode, make_radiomics(config)) if workers == 1
               else parallel_cases(todo, inputs, config, min(workers, len(todo))))
    peak_gpu = encode.peak_gpu_bytes()
    stop, memory = Event(), [0.0]
    monitor = Thread(target=monitor_system_ram, args=(stop, memory), daemon=True)
    monitor.start()
    started = time.monotonic()
    try:
        for index, (record, crops) in enumerate(records, start=1):
            pid = record["participant_id"]
            if crops is not None:
                encode_start = time.monotonic()
                try:
                    record["features"].update(embedding_features(crops, encode))
                    record["status"] = "success"
                except CASE_ERRORS as exc:
                    mark_failure(record, exc)
                encode_elapsed = time.monotonic() - encode_start
                record["pilot"]["t_dinov2_s"] = encode_elapsed
                record["wall_seconds"] += encode_elapsed
            peak_gpu = max(peak_gpu, encode.peak_gpu_bytes())
            record["pilot"].update(t_total_s=record["wall_seconds"], peak_gpu_vram_mib=peak_gpu / 2**20,
                                   peak_system_ram_gib=memory[0])
            atomic_json(directory / f"{pid}.json", record)
            completed[pid] = record
            signature["invocation_wall_seconds"] = time.monotonic() - started
            if index % CHECKPOINT_EVERY == 0:
                publish(output, completed, signature, peak_gpu)
            print(f"{pid} {record['status']} ({index}/{len(todo)})", flush=True)
    finally:
        stop.set()
        monitor.join()
        signature["invocation_wall_seconds"] = time.monotonic() - started
        publish(output, completed, signature, peak_gpu)
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inputs"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pilot-stratified", action="store_true",
                        help="Sample both field-strength and outcome strata (default pilot size 12).")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--radiomics-config", "--params", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if (args.limit is not None and args.limit <= 0) or args.workers < 1:
        parser.error("--limit and --workers must be positive.")
    from .build_soop_manifest import PROJECT, RELEASED_SPLITS

    patients = read_manifest(args.manifest)
    with (PROJECT / "data" / RELEASED_SPLITS[0]).open(encoding="utf-8", newline="") as handle:
        included = {row["participant_id"] for row in csv.DictReader(handle)}
    if not included <= {row["participant_id"] for row in patients}:
        parser.error("The manifest is missing released cohort members.")
    patients = [row for row in patients if row["participant_id"] in included]
    selected = selected_ids(patients, args.limit, args.pilot_stratified, args.output_dir, args.resume)
    if not selected:
        parser.error("The manifest has no eligible 1.5T or 3.0T subjects.")
    inputs = {row["participant_id"]: image_inputs(row) for row in patients}
    field_by_id = {row["participant_id"]: {
            "field_strength_T": "1.5" if row["split_role"] == ROLES[0] else "3.0",
            "scanner_model": row.get("scanner_model", ""),
        } for row in patients}
    # Pass participant IDs only after optional pilot selection.
    selected_cases = [{"participant_id": row["participant_id"]} for row in selected]
    completed = run_extraction(selected_cases, inputs, args.output_dir, args.radiomics_config, args.device,
                               pilot_fields=field_by_id, pilot_mode=args.pilot_stratified,
                               workers=args.workers, resume=args.resume)
    return int(any(completed[row["participant_id"]]["status"] == "failed" for row in selected_cases))


if __name__ == "__main__":
    raise SystemExit(main())
