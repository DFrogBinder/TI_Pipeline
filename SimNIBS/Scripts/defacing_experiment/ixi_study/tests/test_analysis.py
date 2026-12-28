from types import SimpleNamespace
import numpy as np
import pytest
import nibabel as nib

from defacing_experiment.ixi_study import analysis as a
from defacing_experiment.ixi_study.study import tasks, METHODS, PRESETS


def test_native_metrics_inverse_and_weighted_brain_overlap(tmp_path):
    labels = np.zeros((8, 8, 8), "i2")
    labels[3, 1, 1] = 17
    labels[4, 1, 1] = 11129
    atlas = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(labels, np.eye(4)), atlas)
    inverse = np.eye(4)
    inverse[:3, 3] = [-10, 0, 0]
    field = SimpleNamespace(
        tetra_centres=np.array(
            [
                [13.0, 1.0, 1.0],
                [14.0, 1.0, 1.0],
                [15.0, 1.0, 1.0],
                [13.0, 1.0, 1.0],
                [13.0, 1.0, 1.0],
            ]
        ),
        values=np.array([0.6, 0.2, 0.1, 0.8, 100.0]),
        tetra_tags=np.array([2, 2, 1, 3, 5]),
        tetra_volumes=np.array([2.0, 3.0, 94.0, 1.0, 3.0]),
    )
    m = a.metrics(field, atlas, inverse, "left_hippocampus")
    assert m["target_p95_v_m"] == m["target_mean_v_m"] == 0.6
    assert m["target_above_0_2_mm3"] == 2
    assert m["brain_above_0_2_mm3"] == 3
    assert m["top5_in_target_mm3"] == 2
    assert m["top5_target_fraction"] == 1
    assert m["top5_brain_fraction"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="support"):
        a.metrics(field, atlas, np.eye(4), "left_m1")


def test_tied_cutoff_fractional_volume():
    weights = a.strongest(np.ones(4), np.array([4.0, 1.0, 3.0, 2.0]))
    np.testing.assert_allclose(weights, [0.2, 0.05, 0.15, 0.1])


def test_placed_electrode_displacement_is_in_original_frame():
    pose = np.array([[0, -1, 0, 3], [1, 0, 0, -7], [0, 0, 1, 2], [0, 0, 0, 1]])
    baseline = {}
    for method, point in [("intact", [1, 4, 0]), ("AFNI", [3, 5, 0])]:
        task = a.Task("IXI100", "straightened", method, 1, "left_m1")
        (row,) = a.placed_electrodes(task, {"C3": point}, pose, baseline)
    assert (row["x_mm"], row["y_mm"], row["z_mm"]) == (-2, -4, 2)
    assert (row["dx_mm"], row["dy_mm"], row["dz_mm"]) == (-1, 2, 0)
    assert row["displacement_mm"] == pytest.approx(np.sqrt(5))


def test_paired_contrasts_and_completeness():
    subjects = [f"IXI{i:03}" for i in range(100, 120)]
    rows = []
    for t in tasks(subjects)["simulation"]:
        d = METHODS.index(t.method) * (1 + subjects.index(t.subject))
        base = 100 if t.position == "straightened" else 10
        value = base + d * (2 if t.position == "straightened" else 1) + t.repeat
        rows.append(
            dict(
                subject=t.subject,
                position=t.position,
                method=t.method,
                target=t.target,
                repeat=t.repeat,
                target_p95_v_m=value,
            )
        )
    means, changes, summary = a.compare(rows, subjects, ["target_p95_v_m"])
    assert len(means) == 480
    assert len(changes) == 600
    assert len(summary) == len(PRESETS) * 5 * 3
    row = next(
        r
        for r in summary
        if r["method"] == "PyDeface" and r["contrast"] == "straightened_minus_original"
    )
    assert row["n"] == 20
    assert row["mean_change"] == 10.5
    assert row["ci_low"] == pytest.approx(7.731, abs=0.005)
    assert row["ci_high"] == pytest.approx(13.269, abs=0.005)
    assert row["p_holm"] >= row["p"]
    with pytest.raises(ValueError, match="repeat"):
        a.compare(rows[:-1], subjects, ["target_p95_v_m"])
    with pytest.raises(ValueError, match="repeat"):
        a.compare(rows[:-1] + [rows[-2]], subjects, ["target_p95_v_m"])


def test_tissue_and_mask_overlap_in_original_frame():
    xyz = np.zeros((6, 6, 6), "i2")
    xyz[2, 2, 2] = 2
    xyz[3, 2, 2] = 1
    transform = np.eye(4)
    transform[0, 3] = -1
    straight = nib.Nifti1Image(np.roll(xyz, 1, axis=0), np.eye(4))
    mapped = a.in_original(straight, (xyz.shape, np.eye(4)), transform)
    np.testing.assert_array_equal(mapped, xyz)
    assert a.dice(mapped > 0, xyz > 0) == 1
    assert a.dice(mapped == 1, xyz > 0) == pytest.approx(2 / 3)
    assert a.dice(mapped == 3, xyz == 3) is None
