import numpy as np
import nibabel as nib
import pytest

from defacing_experiment.ixi_study import preparation as prep
from defacing_experiment.ixi_study.study import METHODS, Study, file_hash
from defacing_experiment.ixi_study.records import produce, checked


def image(data, affine=np.eye(4)):
    return nib.Nifti1Image(np.asarray(data, dtype="f4"), affine)


def test_rigid_direction_and_expanded_grid():
    a = np.zeros((12, 14, 16))
    a[2:8, 1:11, 3:9] = 2
    t1 = image(a)
    t2 = image(np.roll(a, 2, axis=1))
    t1_to_t2 = np.eye(4)
    t1_to_t2[1, 3] = 2
    straight_to_t1 = np.array(
        [[0, -1, 0, 9], [1, 0, 0, 3], [0, 0, 1, -6], [0, 0, 0, 1]]
    )
    ref = image(np.ones((6, 6, 6)))
    for to_t1 in (np.eye(4), straight_to_t1):
        grid = prep.covering_grid(ref, [(t1, to_t1), (t2, t1_to_t2 @ to_t1)])
        y = prep.resample(t1, grid, to_t1)
        z = prep.resample(t2, grid, t1_to_t2 @ to_t1)
        np.testing.assert_array_equal(y, z)
        assert np.count_nonzero(y) == np.count_nonzero(a)
        assert nib.aff2axcodes(grid[1]) == ("R", "A", "S")
        assert not prep.cropped(t1, grid, to_t1)
        assert prep.cropped(t1, (ref.shape, ref.affine), to_t1)
    with pytest.raises(ValueError, match="rigid"):
        prep.rigid(np.diag([1, 2, 1, 1]))


def test_original_grid_matches_reference_spacing_without_rotating_head():
    from scipy.spatial.transform import Rotation

    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("x", 12, degrees=True).as_matrix() @ np.diag(
        [0.94, 0.94, 1.2]
    )
    source = image(np.ones((15, 20, 25)), affine)
    grid = prep.covering_grid(source, [(source, np.eye(4))], spacing=np.ones(3))
    np.testing.assert_allclose(nib.affines.voxel_sizes(grid[1]), 1)
    np.testing.assert_allclose(
        grid[1][:3, :3], affine[:3, :3] / nib.affines.voxel_sizes(affine)
    )
    assert not prep.cropped(source, grid, np.eye(4))


def test_fractional_pydeface_mask_preserves_small_retention():
    original = np.full((2, 2, 2), 5000, dtype=np.float32)
    keep = np.ones_like(original)
    keep[0] = 8.856878e-6
    mask, ambiguous = prep.removal(original, original * keep, keep)
    np.testing.assert_array_equal(1 - mask, keep)
    assert not ambiguous.any()


def test_transfer_and_ambiguity():
    a = np.ones((9, 9, 9))
    b = a * 42
    a[1, 1, 1] = 0
    out = a.copy()
    out[:3] = 0
    mask, ambiguous = prep.removal(a, out)
    assert ambiguous[1, 1, 1]
    assert np.array_equal(a * (1 - mask), out)
    assert (b * (1 - mask))[0, 1, 1] == 0
    out[5] = 3
    with pytest.raises(ValueError, match="reproduce"):
        prep.removal(a, out)
    keep = np.ones_like(a)
    keep[:2] = 0
    keep[2] = 0.25
    mask, ambiguous = prep.removal(a, a * keep, keep)
    np.testing.assert_array_equal(1 - mask, keep)
    assert not ambiguous.any()


@pytest.mark.parametrize("method", METHODS[1:])
def test_defacer_contract(method, tmp_path, monkeypatch):
    a = np.ones((9, 10, 11), "f4")
    b = a * 2
    affine = np.eye(4)
    if method == "AFNI":
        a[0, 0, 0] = 0
        # IXI276 has an oblique T1w and an axis-aligned AFNI face header.
        angle = np.deg2rad(1.66)
        affine[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        affine[:3, 3] = [-120, -105, -144]
    brain = a.copy()
    brain[:4] = 0
    for name, data in [("t1", a), ("t2", b), ("brain", brain)]:
        nib.save(image(data, affine), tmp_path / f"{name}.nii.gz")
    study = Study(tmp_path)
    monkeypatch.setattr(Study, "path", lambda self, key: tmp_path / key)
    calls = []

    def fake(cmd, cwd):
        calls.append(cmd)
        keep = a.copy()
        keep[:2] = 0
        filename = "tool.deface.nii.gz" if method == "AFNI" else "tool.nii.gz"
        nib.save(image(a * keep, affine), cwd / filename)
        if method in ("PyDeface", "FSL-Deface"):
            nib.save(image(keep), cwd / "keep.nii.gz")
        elif method == "AFNI":
            # AFNI reports the face region separately and can discard isolated signal.
            face_affine = np.eye(4)
            face_affine[:3, 3] = affine[:3, 3]
            nib.save(image(1 - keep, face_affine), cwd / "tool.face.nii.gz")
            output = a * keep
            output[3, 0, 0] = 0
            nib.save(image(output, affine), cwd / filename)

    monkeypatch.setattr(prep, "run", fake)
    dest = tmp_path / method
    prep.deface(study, method, tmp_path, dest)
    assert len(calls) == 1
    assert (dest / "tool.nii.gz").exists()
    assert np.array_equal(
        nib.load(dest / "t2.nii.gz").get_fdata(),
        b * (1 - nib.load(dest / "removal.nii.gz").get_fdata()),
    )
    assert not nib.load(dest / "t2.nii.gz").get_fdata()[:2].any()
    assert (dest / "qc.json").exists()
    if method == "AFNI":
        assert prep.read_json(dest / "qc.json")["afni_face_grid"] == "axis_aligned"
        for name in ("t1", "t2", "removal", "ambiguous"):
            np.testing.assert_allclose(
                nib.load(dest / f"{name}.nii.gz").affine, affine, atol=1e-6
            )
        assert nib.load(dest / "t2.nii.gz").get_fdata()[3, 0, 0] == 0
        assert nib.load(dest / "ambiguous.nii.gz").get_fdata()[0, 0, 0] == 0
        assert nib.load(dest / "ambiguous.nii.gz").get_fdata()[3, 0, 0] == 1


@pytest.mark.parametrize("change", ["shift", "flip", "spacing", "shape"])
def test_afni_face_rejects_mismatched_lattice(change):
    affine = np.eye(4)
    affine[:2, :2] = [[0.8, -0.6], [0.6, 0.8]]
    t1 = image(np.ones((9, 10, 11)), affine)
    face = np.eye(4)
    shape = t1.shape
    if change == "shift":
        face[0, 3] = 1
    elif change == "flip":
        face[1, 1] = -1
    elif change == "spacing":
        face[2, 2] = 2
    else:
        shape = (9, 11, 10)
    with pytest.raises(ValueError, match="AFNI face grid"):
        prep.afni_face(image(np.ones(shape), face), t1)


@pytest.mark.parametrize(
    "status,diagnostic,retry",
    [
        (252, "GCAhistoScaleImageIntensities: could not find wm peak", True),
        (252, "unrelated error", False),
        (1, "GCAhistoScaleImageIntensities: could not find wm peak", False),
    ],
)
def test_mri_deface_retry_preserves_original_signal(
    tmp_path, monkeypatch, status, diagnostic, retry
):
    a = np.full((6, 6, 6), 3200.5, dtype=np.float32)
    a[0] = 0
    a[1] = 0.02
    a[2] = 11500
    brain = np.zeros_like(a)
    brain[3:] = 1
    for name, data in [("t1", a), ("t2", a + 1), ("brain", brain)]:
        nib.save(image(data), tmp_path / f"{name}.nii.gz")
    monkeypatch.setattr(Study, "path", lambda self, key: tmp_path / key)
    monkeypatch.setattr(prep, "overlay", lambda *args, **kwargs: None)
    dest = tmp_path / "MRI_Deface"
    calls = []

    def fake(cmd, cwd):
        calls.append(cmd)
        if len(calls) == 1:
            (cwd / "commands.log").write_bytes(diagnostic.encode() + b"\0")
            raise prep.ToolFailure(cmd[0], status, cwd)
        assert cmd[1:3] == ["-noiscale", "input_scaled.nii.gz"]
        scaled = nib.load(cwd / cmd[2])
        assert scaled.header.get_data_dtype() == np.float32
        data = np.asarray(scaled.dataobj).copy()
        assert np.array_equal(data == 0, a == 0)
        assert data.max() == 255 and np.all(data[brain > 0] == 144)
        data[1] = 0
        nib.save(image(data), cwd / cmd[-1])

    monkeypatch.setattr(prep, "run", fake)
    if not retry:
        with pytest.raises(prep.ToolFailure):
            prep.deface(Study(tmp_path), "MRI_Deface", tmp_path, dest)
        assert len(calls) == 1
        return
    prep.deface(Study(tmp_path), "MRI_Deface", tmp_path, dest)
    assert len(calls) == 2
    qc = prep.read_json(dest / "qc.json")
    assert qc["retry"]["initial_command"] == calls[0]
    assert qc["command"] == calls[1] and qc["review_required"]
    mask = nib.load(dest / "removal.nii.gz").get_fdata()
    assert np.all(mask[1] == 1) and np.count_nonzero(mask) == a[1].size
    for name, original in [("t1", a), ("t2", a + 1)]:
        np.testing.assert_array_equal(
            nib.load(dest / f"{name}.nii.gz").get_fdata(), original * (1 - mask)
        )


def test_attempts_preserve_failure_and_reject_corruption(tmp_path):
    source = tmp_path / "input"
    source.write_text("data")
    root = tmp_path / "task"

    def fail(directory):
        (directory / "partial").write_text("interrupted")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        produce(root, {"input": file_hash(source)}, fail)

    def finish(directory):
        (directory / "file").write_text("complete")
        return {"result": "file"}

    receipt = produce(root, {"input": file_hash(source)}, finish)
    assert (root / "attempts/attempt_001/partial").exists()
    assert produce(root, {"input": file_hash(source)}, fail) == receipt
    assert receipt["attempt"] == 2
    with pytest.raises(ValueError, match="inputs"):
        produce(root, {"input": "changed"}, finish)
    (root / "attempts/attempt_002/file").write_text("bad")
    with pytest.raises(ValueError, match="Checksum"):
        checked(root)


@pytest.mark.parametrize("deface_only", [False, True])
def test_prepare_subject_reuses_transforms(tmp_path, monkeypatch, deface_only):
    subject = "IXI100"
    t1 = np.zeros((12, 12, 12), dtype=np.float32)
    t1[2:10, 2:10, 2:10] = 1
    t2 = np.roll(t1, 1, axis=0)
    for name, data in [("t1", t1), ("t2", t2), ("ref", t1)]:
        nib.save(image(data), tmp_path / (name + ".nii.gz"))
    monkeypatch.setattr(Study, "path", lambda self, key: tmp_path / "ref.nii.gz")
    calls = []

    def register(directory, fixed, moving, name):
        calls.append(name)
        matrix = np.eye(4)
        matrix[0, 3] = 1 if name == "aligned_t2" else -2
        return matrix

    monkeypatch.setattr(prep, "register", register)
    monkeypatch.setattr(prep, "make_atlas", lambda *args: calls.append("atlas"))
    monkeypatch.setattr(prep, "overlay", lambda *args, **kw: None)

    def run(cmd, cwd):
        calls.append(cmd[0])
        nib.save(image(t1), cwd / "bet_mask.nii.gz")

    monkeypatch.setattr(prep, "run", run)
    monkeypatch.setattr(
        prep, "deface", lambda study, method, src, dest: calls.append(method)
    )
    prep.prepare_subject(
        Study(tmp_path),
        subject,
        (tmp_path / "t1.nii.gz", tmp_path / "t2.nii.gz"),
        tmp_path,
        deface_only=deface_only,
    )
    expected = ["aligned_t2", "aligned_head"]
    if not deface_only:
        expected.append("atlas")
    assert calls == expected + ["bet"] + list(METHODS[1:]) * 2
    for pos in ("original", "straightened"):
        brain, a, b = [
            nib.load(tmp_path / pos / "intact" / f"{name}.nii.gz").get_fdata()
            for name in ("brain", "t1", "t2")
        ]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, brain)
        np.testing.assert_allclose(
            np.loadtxt(tmp_path / pos / "to_original.txt")
            @ np.loadtxt(tmp_path / pos / "from_original.txt"),
            np.eye(4),
        )


def test_oblique_nifti_header_agrees_with_charm(tmp_path):
    from scipy.spatial.transform import Rotation

    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("xyz", [0.7, 0.3, 0.04]).as_matrix()
    affine[:3, 3] = [-90, -110, -120]
    prep.save(tmp_path / "test.nii.gz", np.ones((8, 8, 8), "f4"), affine)
    img = nib.load(tmp_path / "test.nii.gz")
    np.testing.assert_allclose(img.get_qform(), img.get_sform(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("deface_only", [False, True])
def test_failed_preparation_blocks_review_and_checks_transferred_files(
    tmp_path, monkeypatch, deface_only
):
    import csv
    from defacing_experiment.ixi_study.study import code_hashes

    study = Study(tmp_path)
    subjects = [f"IXI{i:03}" for i in range(100, 120)]
    (tmp_path / "study.json").write_text("{}")
    report = {
        "ready": True,
        "settings_sha256": file_hash(tmp_path / "study.json"),
        "versions": {},
        "runtime": {"simnibs": "4.6.0"},
        "code": code_hashes(),
        "inputs": {},
        "executables": {},
        "resources": {},
    }
    monkeypatch.setattr(prep, "runtime", lambda: report["runtime"])
    monkeypatch.setattr(prep, "preflight", lambda *a, **kwargs: report)
    monkeypatch.setattr(prep, "cohort", lambda *a: {s: () for s in subjects})
    monkeypatch.setattr(Study, "path", lambda *a: tmp_path)

    def make(study, subject, pair, out, **kwargs):
        (out / "scan").write_text(subject)
        return {"subject": subject}

    monkeypatch.setattr(prep, "prepare_subject", make)
    if deface_only:
        # A completed participant from before the retry must retain its receipt.
        earlier = {k: v for k, v in report.items() if k != "ready"}
        earlier["mode"] = "deface_only"
        earlier["code"] = {
            **report["code"],
            "defacing_experiment/ixi_study/preparation.py": prep.PRE_RETRY_SHA256,
        }
        inputs = {"study": prep.digest(earlier), "subject": subjects[0]}
        root = tmp_path / "preparation" / subjects[0]
        receipt = produce(root, inputs, lambda out: make(study, subjects[0], (), out))
        report.update(pending_participants=19, scope={"defaced_pairs": 200})
        result = prep.prepare(study, deface_only=True)
        assert result["defaced"] == 20
        assert result["defaced_pairs"] == 200
        assert (tmp_path / "defaced.json").is_file()
        manifest = prep.read_json(tmp_path / "defaced.json")
        assert manifest["prior_defacing"]["subjects"] == [subjects[0]]
        assert manifest["prior_defacing"]["study_sha256"] == inputs["study"]
        assert checked(root) == receipt
        assert not study.manifest.exists()
        assert not (tmp_path / "review.csv").exists()
        assert prep.prepare(study, deface_only=True) == result
        report["versions"] = {"mri_deface": "changed"}
        with pytest.raises(ValueError, match="Changed inputs"):
            prep.prepare(study, deface_only=True)
        report["versions"] = {}
        (tmp_path / "preparation/IXI100/attempts/attempt_001/scan").write_text(
            "corrupted"
        )
        with pytest.raises(ValueError, match="Checksum"):
            prep.prepare(study, deface_only=True)
        return
    prep.prepare(study)
    with pytest.raises(ValueError, match="pending"):
        prep.prepared(study)
    review = tmp_path / "review.csv"
    with review.open() as stream:
        rows = list(csv.DictReader(stream))
    with review.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, reviewer="Synthetic", decision="approved"))
    assert prep.prepared(study, verify_all=True)["subjects"] == subjects
    (tmp_path / "preparation/IXI100/attempts/attempt_001/scan").write_text("corrupted")
    with pytest.raises(ValueError, match="Checksum"):
        prep.prepared(study, verify_all=True)
