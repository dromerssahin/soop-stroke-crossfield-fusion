"""Lock the SOOP discharge mRS cohort from anonymous S3 metadata only."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from math import isfinite
from urllib.parse import quote
from xml.etree import ElementTree

import requests

PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / "outputs/inputs"
MANIFEST = CACHE / "soop_cohort_manifest.csv"
AUDIT = PROJECT / "outputs/audits/manifest_lock_audit.json"
INVENTORY = CACHE / "s3_objects.json"
SIDECAR_CACHE = CACHE / "scanner_sidecars"
OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds004889/"
SIDECAR_LIMIT = 100_000
SCANNER_FIELDS = ("Manufacturer", "ManufacturersModelName", "MagneticFieldStrength")
MANIFEST_SHA = "2185909857dfcb5cd63013c599240aa8c90fa45bc8694d7bac88492c4f2a60e2"
RELEASED_SPLITS = ("cohort_split_ids.csv", "excluded_voxel_cap_ids.csv")
PUBLIC_ROLES = {'train_cv': 'train_cv_1.5T', 'external_holdout_3t': 'holdout_3.0T'}
AUDITED_FIELDS = ("participant_id", "split_role", "field_strength", "scanner_model")

ASSETS = ("trace", "adc", "acute_mask", "chronic_mask")
SPLITS = ("train_cv", "external_holdout_3t", "excluded_unknown_field")
CLINICAL = ("nihss", "age", "sex", "priorstroke", "etiology")
COLUMNS = (
    "participant_id", *(f"{asset}_{suffix}" for asset in ASSETS for suffix in ("url", "bytes")),
    "split_role", "mrs_discharge", "y_unfavorable_mrs36", "y_mortality_mrs6",
    *CLINICAL, "scanner_manufacturer", "scanner_model", "field_strength",
)
NULLS = {"", "na", "n/a", "nan", "null", "none"}


class AuditError(Exception):
    """An audit input is missing, malformed, or outside the metadata limits."""


def public_metadata(url, *, params=None, limit, mime, expected_size=None):
    if expected_size is not None and expected_size > limit:
        raise AuditError(f"Listed object exceeds the {limit:,}-byte limit.")
    with requests.Session() as session:
        session.trust_env = False  # No netrc credentials for anonymous S3 requests.
        with session.get(url, params=params, stream=True, allow_redirects=False, timeout=(5, 12),
                         headers={"User-Agent": "SOOP-Metadata-Audit/1.0"}) as response:
            if response.status_code != 200:
                raise AuditError(f"S3 HTTP {response.status_code}")
            size = response.headers.get("Content-Length", "")
            if size.isdecimal() and int(size) > limit:
                raise AuditError(f"Content-Length exceeds the {limit:,}-byte limit.")
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type not in mime | {"", "application/octet-stream", "binary/octet-stream"}:
                raise AuditError(f"Unexpected metadata Content-Type {content_type!r}.")
            body = bytearray()
            for chunk in response.iter_content(chunk_size=16_384):
                if len(body) + len(chunk) > limit:
                    raise AuditError(f"Response exceeds the {limit:,}-byte limit.")
                body.extend(chunk)
    return bytes(body)


def list_objects(fetch):
    objects = {}
    params = {"list-type": "2", "prefix": PREFIX}
    seen_tokens = set()
    while True:
        raw = fetch(OPENNEURO_S3 + "/", params=params, limit=2_000_000,
                    mime={"application/xml", "text/xml"})
        page = ElementTree.fromstring(raw)
        if page.tag.rsplit("}", 1)[-1] != "ListBucketResult":
            raise AuditError("Expected an S3 ListBucketResult.")
        for row in page.findall("{*}Contents"):
            key, size = row.findtext("{*}Key", ""), row.findtext("{*}Size", "")
            if not key.startswith(PREFIX) or not size.isdecimal() or key in objects:
                raise AuditError("Invalid or duplicate S3 object entry.")
            objects[key] = int(size)
        truncated = page.findtext("{*}IsTruncated")
        if truncated == "false" and objects:
            return objects
        token = page.findtext("{*}NextContinuationToken")
        if truncated != "true" or not token or token in seen_tokens:
            raise AuditError("S3 pagination missing, empty, or stalled.")
        seen_tokens.add(token)
        params = {**params, "continuation-token": token}


def object_url(key):
    return f"{OPENNEURO_S3}/{quote(key, safe='/')}"


def scanner_fields(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise AuditError("Expected a JSON sidecar object.")
    if "ManufacturersModelName" not in obj and "ManufacturerModelName" in obj:
        obj["ManufacturersModelName"] = obj["ManufacturerModelName"]
    values = {}
    for key in SCANNER_FIELDS:
        value = obj.get(key)
        if type(value) not in {str, int, float} or str(value).strip().casefold() in {"", "na", "n/a", "unknown", "none"}:
            continue
        if key == "MagneticFieldStrength":
            try:
                value = float(str(value).strip().lower().removesuffix("t").strip())
            except ValueError:
                continue
            if not isfinite(value) or value <= 0:
                continue
        else:
            value = str(value).strip()
        values[key] = value
    return values


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_report = Path(directory) / path.name
        temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary_report.replace(path)


def verify_released_split(rows, directory):
    def fields(row, role):
        return row["participant_id"], role, float(row["field_strength"]), row["scanner_model"]

    expected = []
    for filename in RELEASED_SPLITS:
        with (directory / filename).open(encoding="utf-8", newline="") as handle:
            expected.extend(fields(row, row["split_role"]) for row in csv.DictReader(handle))
    actual = [fields(row, PUBLIC_ROLES.get(row["split_role"], "")) for row in rows if row["field_strength"]]
    if len(actual) != len(rows) or Counter(actual) != Counter(expected):
        raise AuditError("Computed participant IDs, field strengths or scanner assignments differ from the release.")


def clinical_rows(path):
    eligible, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required = {"participant_id", "acuteischaemicstroke", "gs_rankin_6isdeath", *CLINICAL}
        if not required.issubset(reader.fieldnames or []):
            raise AuditError(f"Missing clinical columns {sorted(required - set(reader.fieldnames or []))}.")
        for row in reader:
            pid = row["participant_id"]
            if not re.fullmatch(r"sub-[A-Za-z0-9]+", pid or "") or pid in seen:
                raise AuditError(f"Invalid or duplicate participant ID {pid!r}.")
            seen.add(pid)
            if any(row[name] is None for name in required):
                raise AuditError(f"Incomplete clinical row for {pid}.")
            if row["acuteischaemicstroke"].strip().casefold() not in {"1", "1.0", "yes", "true"}:
                continue
            score = row["gs_rankin_6isdeath"].strip()
            if score.casefold() in NULLS:
                continue
            if not re.fullmatch(r"[0-6](?:\.0+)?", score):
                raise AuditError(f"Invalid discharge mRS for {pid}.")
            mrs = int(score[0])
            eligible[pid] = {
                "mrs_discharge": mrs, "y_unfavorable_mrs36": int(mrs >= 3), "y_mortality_mrs6": int(mrs == 6),
                **{name: "" if row[name].strip().casefold() in NULLS else row[name].strip() for name in CLINICAL},
            }
    return eligible


def asset_keys(pid):
    # SOOP v1.1.2 places the TRACE and ADC reconstructions in the same DWI directory.
    dwi = f"{PREFIX}{pid}/dwi/{pid}"
    mask = f"{PREFIX}derivatives/lesion_masks/{pid}/dwi/{pid}_space-TRACE_desc-lesion"
    return {"trace": f"{dwi}_rec-TRACE_dwi.nii.gz", "adc": f"{dwi}_rec-ADC_dwi.nii.gz",
            "acute_mask": f"{mask}Acute_mask.nii.gz", "chronic_mask": f"{mask}Chronic_mask.nii.gz"}


def scanner_assignment(records):
    fields = {entry["MagneticFieldStrength"] for entry in records if "MagneticFieldStrength" in entry}
    result = {"field_strength": "", "scanner_model": "", "scanner_manufacturer": "", "split_role": SPLITS[2]}
    for source, column in (("Manufacturer", "scanner_manufacturer"),
                           ("ManufacturersModelName", "scanner_model")):
        values = {entry[source].casefold(): entry[source] for entry in reversed(records) if entry.get(source)}
        result[column] = next(iter(values.values())) if len(values) == 1 else ("CONFLICT" if values else "")
    if len(fields) > 1:
        return result, "conflicting_field_strength"
    if not fields:
        return result, "missing_field_strength"
    field = fields.pop()
    result["field_strength"] = field
    result["split_role"] = {1.5: SPLITS[0], 3.0: SPLITS[1]}.get(field, SPLITS[2])
    return result, None if result["split_role"] != SPLITS[2] else "unsupported_field_strength"


def fetch_with_retry(url, **options):
    for attempt in range(3):
        try:
            return public_metadata(url, **options)
        except (requests.ConnectionError, requests.Timeout, AuditError) as exc:
            retryable = isinstance(exc, requests.RequestException) or str(exc) in {
                "S3 HTTP 429", "S3 HTTP 500", "S3 HTTP 502", "S3 HTTP 503", "S3 HTTP 504",
            }
            if not retryable or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def scanner_sidecar(key, objects, fetch, cache):
    size = objects.get(key)
    if not size:
        return {}, "not_in_inventory"
    if size > SIDECAR_LIMIT:
        return {}, "oversized"
    token = sha256(f"{key}:{size}".encode()).hexdigest()
    destination = cache / f"{token}.json" if cache is not None else None
    if destination is not None and destination.is_file():
        try:
            return scanner_fields(destination.read_bytes()), None
        except (AuditError, ValueError):
            pass
    try:
        body = fetch(object_url(key), limit=SIDECAR_LIMIT, expected_size=size,
                     mime={"application/json", "text/json", "text/plain"})
        if len(body) != size:
            raise AuditError(f"Sidecar byte count changed ({size} to {len(body)}).")
        fields = scanner_fields(body)
        if destination is not None:
            write_report(destination, {k: v for k, v in fields.items() if k in {
                "Manufacturer", "ManufacturersModelName", "MagneticFieldStrength",
            }})
        return fields, None
    except (requests.RequestException, AuditError, ValueError) as exc:
        return {}, f"request_or_parse_error: {exc}"


def build_rows(clinical, objects, fetch, cache=None):
    candidates = {}
    missing_assets = Counter()
    for pid in sorted(clinical):
        keys = asset_keys(pid)
        missing = [name for name in ASSETS[:3] if not objects.get(keys[name])]
        if missing:
            missing_assets.update(missing)
            continue
        candidates[pid] = keys

    def row_for(pid):
        keys = candidates[pid]
        row = {"participant_id": pid, **clinical[pid]}
        for name, key in keys.items():
            size = objects.get(key, 0)
            row[f"{name}_url"] = object_url(key) if size else ""
            row[f"{name}_bytes"] = size
        sidecars = [keys[name].removesuffix(".nii.gz") + ".json" for name in ASSETS[:2]]
        evidence = [scanner_sidecar(key, objects, fetch, cache) for key in sidecars]
        scanner, reason = scanner_assignment([fields for fields, _ in evidence])
        issues = [{"key": key, "reason": err} for key, (_, err) in zip(sidecars, evidence) if err]
        return {**row, **scanner}, reason, issues

    with ThreadPoolExecutor(max_workers=6) as pool:
        assessed = list(pool.map(row_for, candidates))
    rows = [row for row, _, _ in assessed]
    exclusions = {row["participant_id"]: reason for row, reason, _ in assessed if reason}
    issues = {row["participant_id"]: err for row, _, err in assessed if err}
    return rows, dict(missing_assets), exclusions, issues


def summarize(rows):
    result = {}
    for split in SPLITS:
        group = [row for row in rows if row["split_role"] == split]
        pos = int(sum(row["y_unfavorable_mrs36"] for row in group))
        result[split] = {"participants": len(group), "unfavorable": pos, "both_outcome_classes": 0 < pos < len(group),
                         "unfavorable_prevalence": pos / len(group) if group else None,
                         "deaths": sum(row["y_mortality_mrs6"] for row in group),
                         "chronic_mask_available": sum(bool(row["chronic_mask_url"]) for row in group),
                         "scanner_models": dict(sorted(Counter(row["scanner_model"] or "unknown" for row in group).items())),
                         "asset_bytes": sum(row[f"{name}_bytes"] for row in group for name in ASSETS)}
    return result


def markdown_summary(report):
    lines = ["| Split | N | mRS 3–6 | Scanner models | Chronic masks | Size (GB) |",
             "| --- | ---: | ---: | --- | ---: | ---: |"]
    for role, split in report["splits"].items():
        n = split["participants"]
        prevalence = f"{split['unfavorable']}/{n} ({split['unfavorable_prevalence']:.1%})" if n else "—"
        scanners = ", ".join(f"{model} ({count})" for model, count in split["scanner_models"].items()) or "—"
        lines.append(f"| {role} | {n} | {prevalence} | {scanners.replace('|', ' / ')} | "
                     f"{split['chronic_mask_available']} | {split['asset_bytes'] / 1e9:.9f} |")
    lines += ["", f"**{report['eligible_subjects']} eligible**. "
              f"All eligible assets total **{report['total_bytes'] / 1e9:.9f} GB**. "
              f"Assigned train and holdout assets total **{report['split_assigned_bytes'] / 1e9:.9f} GB**."]
    return "\n".join(lines)


def read_inventory(path, fetch):
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data or any(not key.startswith(PREFIX) or type(size) is not int or size < 0
                           for key, size in data.items()):
            raise AuditError("Invalid cached S3 inventory.")
        return data
    data = list_objects(fetch)
    write_report(path, data)
    return data


def write_lock(manifest, audit_path, rows, report):
    content = StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = content.getvalue().encode()
    report["manifest_sha256"] = sha256(payload).hexdigest()
    if report["manifest_sha256"] != MANIFEST_SHA:
        raise AuditError("Rebuilt manifest differs from the study digest. Check snapshot metadata.")
    if manifest.exists() and manifest.read_bytes() != payload:
        raise AuditError(f"A different manifest is already locked at {manifest}.")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation keeps an existing lock intact even if another builder wins the race.
    if not manifest.exists():
        with NamedTemporaryFile(dir=manifest.parent) as temp:
            temp.write(payload)
            temp.flush()
            try:
                manifest.hardlink_to(temp.name)
            except FileExistsError:
                if manifest.read_bytes() != payload:
                    raise AuditError(f"A different manifest was concurrently locked at {manifest}.") from None
    write_report(audit_path, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=Path, default=CACHE / "participants.tsv")
    parser.add_argument("--inventory", type=Path, default=INVENTORY,
                        help="Full JSON key/byte inventory. Populate by listing S3 if absent.")
    args = parser.parse_args(argv)
    try:
        clinical = clinical_rows(args.participants)
        objects = read_inventory(args.inventory, fetch_with_retry)
        rows, missing, exclusions, issues = build_rows(clinical, objects, fetch_with_retry, SIDECAR_CACHE)
        if not rows:
            raise AuditError("No eligible patients matched the exact SOOP S3 asset paths.")
        if any(issue["reason"].startswith("request_or_parse_error")
               for errors in issues.values() for issue in errors):
            write_report(AUDIT.with_name("manifest_metadata_incomplete.json"), {"sidecar_issues": issues})
            raise AuditError("Sidecar requests or parsing failed. Rerun to resume the metadata cache. "
                             "See outputs/audits/manifest_metadata_incomplete.json.")
        verify_released_split(rows, PROJECT / "data")
        splits = summarize(rows)
        report = {
            "dataset": "ds004889", "snapshot": "1.1.2",
            "clinical_table": str(args.participants),
            "clinical_table_sha256": sha256(args.participants.read_bytes()).hexdigest(),
            "inventory_path": str(args.inventory), "inventory_object_count": len(objects),
            "inventory_sha256": sha256(args.inventory.read_bytes()).hexdigest(),
            "units": "1 GB = 1,000,000,000 bytes, using S3 object sizes",
            "eligible_subjects": len(rows), "acute_mrs_clinical_subjects": len(clinical),
            "missing_required_asset_counts": missing, "split_exclusions": exclusions, "sidecar_issues": issues,
            "splits": splits, "total_bytes": sum(split["asset_bytes"] for split in splits.values()),
            "split_assigned_bytes": sum(splits[role]["asset_bytes"] for role in SPLITS[:2]),
            "validation_design": "Patient-disjoint 1.5T to 3.0T scanner-domain holdout within SOOP.",
            "scanner_assignment_rule": "Use available field values from exact TRACE and ADC sidecars. "
                                       "Exclude missing, conflicting or unsupported patient-level values.",
        }
        write_lock(MANIFEST, AUDIT, rows, report)
        print(markdown_summary(report))
        return 0
    except (OSError, ValueError, AuditError, requests.RequestException) as exc:
        print(f"Manifest lock failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
