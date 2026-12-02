import csv
import pytest

from src import build_soop_manifest as manifest
from src import extract_soop_features as extract
from src import generate_figures, generate_tables, train_eval_models


def test_manifest_labels_scanner_splits_and_exact_assets(tmp_path):
    clinical = tmp_path / "participants.tsv"
    clinical.write_text(
        "participant_id\tacuteischaemicstroke\tgs_rankin_6isdeath\tnihss\tage\tsex\tpriorstroke\tetiology\n"
        "sub-1\t1\t2\t1\t60\tF\t0\tcryptogenic\n"
        "sub-2\tyes\t6.0\t12\t89+\tM\t1\tundetermined\n"
        "sub-3\ttrue\t3\tNA\tNA\tF\t0\tother\n"
        "sub-4\t1\t4\t7\t55\tM\t0\tother\n"
        "sub-5\t1\t3\t7\t55\tM\t0\tother\n"
        "sub-6\t0\t4\t7\t55\tM\t0\tother\n"
        "sub-7\t1\tn/a\t7\t55\tM\t0\tother\n", encoding="utf-8"
    )
    records = manifest.clinical_rows(clinical)
    tokens, objects = {}, {}
    for i, strengths in enumerate(((1.5, 1.5), (3, None), (1.5, 3), (None, None), (1.5, 1.5)), start=1):
        keys = manifest.asset_keys(f"sub-{i}")
        for name in manifest.ASSETS:
            if (name == "chronic_mask" and i != 1) or (name == "acute_mask" and i == 5):
                continue
            objects[keys[name]] = 100
        for name, field in zip(("trace", "adc"), strengths):
            if field is None:
                continue
            key = keys[name].removesuffix(".nii.gz") + ".json"
            body = (f'{{"MagneticFieldStrength":{field},"Manufacturer":"Philips",'
                    '"ManufacturersModelName":"Achieva"}').encode()
            objects[key] = len(body)
            tokens[manifest.object_url(key)] = body

    def fetch(url, **kwargs):
        assert url.endswith(".json") and kwargs["limit"] == 100_000
        return tokens[url]

    rows, missing, exclusions, issues = manifest.build_rows(records, objects, fetch)
    assert [r["split_role"] for r in rows] == [
        "train_cv", "external_holdout_3t", "excluded_unknown_field", "excluded_unknown_field"
    ]
    assert [r["y_unfavorable_mrs36"] for r in rows] == [0, 1, 1, 1]
    assert [r["y_mortality_mrs6"] for r in rows] == [0, 1, 0, 0]
    assert rows[1]["age"] == "89+" and rows[2]["nihss"] == ""
    assert missing == {"acute_mask": 1}
    assert exclusions == {"sub-3": "conflicting_field_strength", "sub-4": "missing_field_strength"}
    assert issues["sub-4"][0]["reason"] == "not_in_inventory"
    counts = manifest.summarize(rows)
    assert sum(s["asset_bytes"] for s in counts.values()) == 1300
    assert counts["train_cv"]["chronic_mask_available"] == 1
    assert counts["external_holdout_3t"]["unfavorable_prevalence"] == 1
    assert extract.image_inputs(rows[0])["acute_mask"][1] == 100

    lock = tmp_path / "data" / "manifest.csv"
    audit = tmp_path / "audits" / "audit.json"
    with pytest.raises(manifest.AuditError, match="study digest"):
        manifest.write_lock(lock, audit, rows, {})
    assert not lock.exists()



def test_oversized_manifest_sidecar_is_not_fetched():
    key = manifest.asset_keys("sub-1")["trace"].removesuffix(".nii.gz") + ".json"
    fields, reason = manifest.scanner_sidecar(key, {key: 100_001}, lambda *a, **k: pytest.fail("unexpected GET"), None)
    assert fields == {} and reason == "oversized"


def test_published_csvs_match_cohort_roles_and_exclusions():
    directory = manifest.PROJECT / "data"
    rows = []
    for filename, count in zip(manifest.RELEASED_SPLITS, (613, 7)):
        with (directory / filename).open(newline="") as handle:
            part = list(csv.DictReader(handle))
        assert len(part) == count
        assert set(part[0]) == set(manifest.AUDITED_FIELDS) | (
            {"projected_voxels_1mm"} if count == 7 else set()
        )
        if count == 7:
            assert all(int(row["projected_voxels_1mm"]) > extract.VOXEL_CAP for row in part)
            assert {row["participant_id"] for row in part} == train_eval_models.EXCLUDED
        rows.extend(part)
    assert len({row["participant_id"] for row in rows}) == 620
    published = {"train_cv_1.5T": "train_cv", "holdout_3.0T": "external_holdout_3t"}
    assert sum(row["split_role"] == "train_cv_1.5T" for row in rows[:613]) == 469
    rebuilt = [dict(row, split_role=published[row["split_role"]]) for row in rows]
    manifest.verify_released_split(rebuilt, directory)
    rebuilt[0]["scanner_model"] = "Different scanner"
    with pytest.raises(manifest.AuditError, match="differ from the release"):
        manifest.verify_released_split(rebuilt, directory)


def test_reporting_uses_standalone_modules():
    assert generate_figures.locked_cohort is generate_tables.locked_cohort
    assert generate_tables.phase3 is train_eval_models
