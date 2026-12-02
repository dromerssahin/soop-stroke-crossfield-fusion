import nibabel as nib
import numpy as np
import pytest

from src import extract_soop_features as extract


def test_perilesional_shell_is_physical_and_excludes_core_and_background():
    acute = np.zeros((21, 21, 21), dtype=bool)
    acute[10, 10, 10] = True
    brain = np.ones_like(acute)
    brain[:8] = False
    shell = extract.perilesional_shell(acute, brain)
    assert shell[15, 10, 10]
    assert not shell[16, 10, 10]
    assert not shell[15, 11, 10]
    assert not shell[7, 10, 10]
    assert not np.any(shell & acute)
    assert not np.any(shell & ~brain)
    assert not extract.perilesional_shell(acute, brain, (2, 1, 1))[13, 10, 10]


@pytest.fixture
def phantom(tmp_path):
    shape = (25, 25, 25)
    x, y, z = np.indices(shape, dtype=np.float32)
    trace = np.where((x >= 2) & (x < 23) & (y >= 2) & (y < 23) & (z >= 2) & (z < 23), 100 + x / 10, 0)
    adc = 4 + x[:24]
    acute = ((x - 12) ** 2 + (y - 11) ** 2 + (z - 13) ** 2 <= 3 ** 2).astype(np.uint8)
    chronic = np.zeros(shape, dtype=np.uint8)
    chronic[18, 18, 18] = 1
    affine = np.eye(4)
    offset = affine.copy()
    offset[0, 3] = .5
    paths = {}
    for name, data, transform in (("trace", trace, affine), ("adc", adc, offset),
                                  ("acute_mask", acute, affine), ("chronic_mask", chronic, affine)):
        img = nib.Nifti1Image(data, transform)
        img.header.set_xyzt_units("mm")
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(img, paths[name])
    return paths, acute


def test_alignment_and_2p5d_dummy_pipeline_is_finite_and_label_free(phantom):
    paths, acute = phantom
    qc = []
    volumes = extract.align_volumes(paths, qc)
    assert volumes.trace.shape == volumes.adc.shape == volumes.acute.shape
    assert volumes.adc[12, 12, 12] == pytest.approx(15.5)
    assert np.array_equal(volumes.acute, acute)
    assert any(event["code"] == "geometry_mismatch_resampled" and event["asset"] == "adc" for event in qc)
    assert np.diag(volumes.affine).tolist() == [1, 1, 1, 1]
    shapes = []

    def encode(crops):
        assert crops.shape == (5, 3, 224, 224)
        assert np.isfinite(crops).all()
        assert set(np.unique(crops[:, 2])) == {0, 1}
        embeddings = np.repeat(crops[:, 0].mean((1, 2))[:, None], 768, axis=1)
        return embeddings, embeddings * 2

    def radiomics(image, mask, affine, include_shape):
        shapes.append(include_shape)
        features = {"original_firstorder_Mean": image[mask].mean()}
        if include_shape:
            features["original_shape_VoxelVolume"] = mask.sum()
        return features

    features = extract.compute_features(paths, encode, radiomics, [])
    assert shapes == [True, False, False, False]
    assert features["acute_lesion_vol_ml"] == pytest.approx(acute.sum() / 1e3)
    assert features["chronic_lesion_vol_ml"] == pytest.approx(.001)
    assert features["acute_lesion_components"] == 1
    assert features["acute_centroid_z_normalized"] == pytest.approx(13 / 24)
    assert len([name for name in features if name.startswith("dinov2_")]) == 3072
    assert all(np.isfinite(value) for value in features.values())
    assert "y_unfavorable_mrs36" not in features and "mrs_discharge" not in features
    assert features["dinov2_patch_mean_0"] == 2 * features["dinov2_mean_0"]
    assert "trace_peri5mm_original_firstorder_Mean" in features


def test_scalar_nifti_trailing_singleton_preserves_spatial_axes_and_affine(tmp_path):
    data = np.arange(12, dtype=np.int16).reshape(3, 4, 1, 1)
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    path = tmp_path / "trace.nii.gz"
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    qc = []
    loaded = extract.image_from_file(path, "trace", qc)
    np.testing.assert_array_equal(loaded.get_fdata(), data[..., 0])
    np.testing.assert_array_equal(loaded.affine, affine)
    assert qc == [{"code": "squeezed_trailing_singleton", "asset": "trace", "source_shape": [3, 4, 1, 1]}]

    nib.save(nib.Nifti1Image(np.concatenate((data, data), axis=-1), affine), path)
    with pytest.raises(extract.PatientError, match="supported 3D"):
        extract.image_from_file(path, "trace", [])


def test_csf_guard_prunes_high_adc_and_uses_small_shell_fallback():
    brain = np.ones((5, 5, 5), dtype=bool)
    shell = np.zeros_like(brain)
    shell[0] = True
    adc = np.ones(brain.shape)
    adc[0, 0, :3] = [10, 20, 30]
    guarded, event = extract.prune_shell(shell, brain, adc)
    assert guarded.sum() == 22 and not guarded[0, 0, :3].any()
    assert event["shell_csf_pruned_fraction"] == pytest.approx(3 / 25)
    assert event["csf_prune_fallback"] is False
    guarded, event = extract.prune_shell(shell, brain, adc, min_voxels=23)
    np.testing.assert_array_equal(guarded, shell)
    assert event["csf_prune_fallback"] and event["shell_csf_pruned_fraction"] == 0


def test_native_contrast_ratios_are_scale_invariant_and_absent_chronic_is_zero():
    raw = {"trace": {"brain": {"p50": 10}, "core": {"p50": 4}, "shell": {"p50": 5}},
           "adc": {"brain": {"p50": 8}, "core": {"p50": 3}, "shell": {"p50": 4}}}
    scaled = {m: {region: {"p50": info["p50"] * factor} for region, info in vals.items()}
              for (m, vals), factor in zip(raw.items(), (100, 0.001))}
    assert extract.relative_contrast(raw, []) == pytest.approx(extract.relative_contrast(scaled, []))
    assert extract.relative_contrast(raw, [])["adc_core_to_peri_p50_ratio"] == .75
    image = np.zeros((3, 3, 3))
    acute = image.astype(bool)
    acute[1, 1, 1] = True
    vols = extract.VolumeSet(image, image, acute, None, np.eye(4))
    geom, _ = extract.lesion_geometry(vols)
    assert geom["has_chronic_mask"] == 0 and geom["chronic_lesion_vol_ml"] == 0.0
