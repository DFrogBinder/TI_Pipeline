import json
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np
import pytest

from defacing_experiment.ixi_study.study import (
    Study,
    check_image,
    cohort,
    describe,
    montages,
    preflight,
    tasks,
)


def ids():
    return [f"IXI{n:03d}" for n in range(100, 120)]


def test_describe_from_empty_directory(tmp_path):
    cli = Path(__file__).resolve().parents[1] / "ixi.sh"
    info = json.loads(subprocess.check_output(["bash", cli, "describe"], cwd=tmp_path))
    assert info == describe()
    assert [
        info[k]
        for k in (
            "participants",
            "charm",
            "meshes",
            "simulations",
            "field_calculations",
        )
    ] == [20, 240, 2400, 4800, 9600]
    assert info["targets"] == ["left_hippocampus", "left_m1"]


def test_tasks_share_meshes_and_exclude_wrong_montage():
    plan = tasks(ids())
    assert len({t.key for t in plan["charm"]}) == 240
    assert len({t.key for t in plan["mesh"]}) == 2400
    assert len({t.key for t in plan["simulation"]}) == 4800
    for i, mesh in enumerate(plan["mesh"]):
        pair = plan["simulation"][2 * i : 2 * i + 2]
        assert [t.mesh_key for t in pair] == [mesh.key, mesh.key]
        assert {t.target for t in pair} == set(montages())
    m1 = montages()["left_m1"]
    assert m1.target_roi == "ctx_lh_G_precentral"
    assert (m1.pair1.anode, m1.pair1.cathode, m1.pair2.anode, m1.pair2.cathode) == (
        "F1",
        "F2",
        "C3",
        "CP3",
    )
    assert m1.pair1.current_a == 0.002


@pytest.mark.parametrize(
    "bad",
    [
        ids()[:19],
        ids()[:19] + ids()[:1],
        ids()[:19] + ["IXI025"],
        ids()[:19] + ["../IXI120"],
    ],
)
def test_bad_cohort(bad):
    with pytest.raises(ValueError):
        tasks(bad)


def test_geometry_and_missing_tools(tmp_path, monkeypatch):
    img = nib.Nifti1Image(np.ones((8, 8, 8), "f4"), np.eye(4))
    img.set_qform(np.diag([2, 1, 1, 1]), 1)
    with pytest.raises(ValueError, match="qform"):
        check_image(img)
    monkeypatch.setenv("PATH", str(tmp_path))
    report = preflight(Study(tmp_path))
    assert not report["ready"]
    assert all(
        t in str(report["errors"])
        for t in ("quickshear", "mri_deface", "afni_refacer2")
    )


def test_cohort_checks_pair_identity(tmp_path):
    path = tmp_path / "cohort.csv"
    path.write_text(
        "participant,t1w,t2w\n"
        + "".join(f"{s},{s}_T1w.nii.gz,{s}_T2w.nii.gz\n" for s in ids())
    )
    assert list(cohort(path)) == ids()
    path.write_text(path.read_text().replace("IXI100_T1w", "IXI101_T1w"))
    with pytest.raises(ValueError, match="duplicate"):
        cohort(path)
    path.write_text(path.read_text().replace("IXI100_T2w.nii.gz", ""))
    with pytest.raises(ValueError, match="one T1w and T2w"):
        cohort(path)


def test_missing_tool_template_blocks_preflight_resources(tmp_path, monkeypatch):
    from defacing_experiment.ixi_study import study as module

    monkeypatch.setenv("FSLDIR", str(tmp_path))
    monkeypatch.setattr(module.shutil, "which", lambda tool: str(tmp_path / tool))
    monkeypatch.setattr(module, "python_entry_point", lambda tool: ["python"])
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **kw: "one\ntwo\n"
    )
    for name in (*module.FSL_RESOURCES, *module.AFNI_RESOURCES):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    missing = tmp_path / module.AFNI_RESOURCES[-1]
    missing.unlink()
    with pytest.raises(ValueError, match=missing.name):
        module.tool_resources()


def test_full_synthetic_local_preflight(tmp_path, monkeypatch):
    from defacing_experiment.ixi_study import study as module

    config = json.loads((module.HERE / "study.example.json").read_text())
    config.update(
        local_min_gib=1,
        reference="ref.nii.gz",
        license="license",
        brain_gca="brain",
        face_gca="face",
    )
    (tmp_path / "study.json").write_text(json.dumps(config))
    for name in ("license", "brain", "face"):
        (tmp_path / name).write_text(name)
    (tmp_path / "cohort.csv").write_text(
        "participant,t1w,t2w\n"
        + "".join(f"{s},{s}_T1w.nii.gz,{s}_T2w.nii.gz\n" for s in ids())
    )
    for i, name in enumerate(
        ["ref"] + [f"{s}_{contrast}" for s in ids() for contrast in ("T1w", "T2w")]
    ):
        data = np.ones((8, 8, 8), "f4")
        data[1, 2, 3] = i + 2
        nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / (name + ".nii.gz"))
    monkeypatch.setattr(module.shutil, "which", lambda tool: str(tmp_path / "license"))
    monkeypatch.setattr(module, "runtime", lambda: {"simnibs": "4.6.0"})
    monkeypatch.setattr(module, "tool_versions", lambda: {"synthetic": "1"})
    monkeypatch.setattr(module, "tool_resources", lambda: {"template": "synthetic"})
    report = preflight(Study(tmp_path))
    assert report["ready"]
    assert len(report["inputs"]) == 45
    assert "utils/targets.csv" in report["code"]
    assert report["montages"]["left_m1"]["pair2"]["anode"] == "C3"
    assert report["resources"] == {"template": "synthetic"}
    config["local_min_gib"] = 10**9
    (tmp_path / "study.json").write_text(json.dumps(config))
    assert not preflight(Study(tmp_path))["ready"]
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 25 * 2**30})()
    )
    report = preflight(Study(tmp_path), deface_only=True)
    assert report["ready"]
    assert report["minimum_free_gib"] == 24
    assert report["scope"]["defaced_pairs"] == 200
    assert "recon-all" not in report["executables"]
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 23 * 2**30})()
    )
    assert not preflight(Study(tmp_path), deface_only=True)["ready"]
