from types import SimpleNamespace
import numpy as np
import pytest

from defacing_experiment.ixi_study import execution as ex
from defacing_experiment.ixi_study.study import Study, tasks, file_hash, montages


def mock_study(tmp_path, monkeypatch):
    study = Study(tmp_path)
    subjects = [f"IXI{i:03}" for i in range(100, 120)]
    manifest = {
        "subjects": subjects,
        "sha256": "abc",
        "review_sha256": "def",
        "runtime": {
            "conductivity": {"1": 0.126, "2": 0.275, "3": 1.654, "4": 0.01, "5": 0.465}
        },
    }
    monkeypatch.setattr(ex, "prepared", lambda *args, **kwargs: manifest)
    monkeypatch.setattr(ex, "prepared_file", lambda *args: tmp_path / "input")
    (tmp_path / "input").write_text("prepared")
    return study, manifest


def test_wave_ranges():
    plan = ex.waves()
    assert [w.count for w in plan] == [240] + [800] * 9 + [1]
    for stage, count in (("charm", 240), ("mesh", 2400), ("simulation", 4800)):
        assert [
            w.start + i for w in plan if w.stage == stage for i in range(w.count)
        ] == list(range(count))
    with pytest.raises(ValueError):
        ex.wave("mesh_3").global_index(800)


def test_stimulation_surfaces_use_triangle_area_and_channel_order(
    tmp_path, monkeypatch
):
    import sys

    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 4.0],
            [3.0, 0.0, 4.0],
            [0.0, 1.0, 4.0],
            [0.0, 0.0, 7.0],
            [1.0, 0.0, 7.0],
            [0.0, 1.0, 7.0],
        ]
    )
    mesh = SimpleNamespace(
        nodes=SimpleNamespace(node_coord=nodes),
        elm=SimpleNamespace(
            tag1=np.array([2101, 2101, 2102]),
            elm_type=np.array([2, 2, 2]),
            node_number_list=np.array([[1, 2, 3, -1], [4, 5, 6, -1], [7, 8, 9, -1]]),
        ),
    )
    reader = SimpleNamespace(read_msh=lambda path: mesh)
    monkeypatch.setitem(sys.modules, "simnibs", SimpleNamespace(mesh_io=reader))
    path = tmp_path / "geometry.msh"
    path.write_text("synthetic")
    centres = ex.electrode_centres(
        {
            "component_geometry_paths": {"1": str(path), "2": str(path)},
            "electrode_names": {"1": ["F1", "F2"], "2": ["C3", "CP3"]},
            "electrode_surface_tags": {"1": [2101, 2102], "2": [2101, 2102]},
        }
    )
    np.testing.assert_allclose(centres["C3"], [5 / 6, 1 / 3, 3])
    np.testing.assert_allclose(centres["F2"], [1 / 3, 1 / 3, 7])


def test_native_runner_and_recovery(tmp_path, monkeypatch):
    import csv
    from defacing_experiment.ixi_study import analysis

    study, manifest = mock_study(tmp_path, monkeypatch)

    def head(study, manifest, task, out):
        for name in (ex.LABEL, ex.CAP, ex.SETTINGS):
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        return {"label_sha256": file_hash(out / ex.LABEL)}

    monkeypatch.setattr(ex, "build_head", head)
    calls = []

    def mesh(**kwargs):
        from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
            _safe_subject,
        )

        _safe_subject(kwargs["subject"])
        path = kwargs["mesh_path"]
        path.write_text("mesh bytes")
        calls.append(kwargs)
        return {
            "mesh_sha256": file_hash(path),
            "label_sha256_after": file_hash(kwargs["label_path"]),
        }

    monkeypatch.setattr(ex, "create_mesh_from_label", mesh)

    class Fake:
        version = "4.6.0"

        def __init__(self, *, stimulation, **kw):
            self.stim = stimulation

        def construct_electrode_geometry(self, source, *, output, **kwargs):
            output.write_text(source.read_text())
            return output

        def geometry_sha256(self, path):
            return file_hash(path)

        def solve_component(self, source, output):
            ex.logging.getLogger("simnibs").warning("synthetic calibration warning")
            output.write_text("field bytes")
            return output

        def combine_ti(self, a, b, out):
            out.write_text("TI")
            return out

        def geometry_metadata(self, pair):
            p = getattr(self.stim, f"pair{pair}")
            return dict(
                pair=pair,
                electrode_names=[p.anode, p.cathode],
                currents_a=[p.current_a, -p.current_a],
                conductivity_by_tag=manifest["runtime"]["conductivity"],
                electrode_surface_tags=[2101, 2102],
            )

    monkeypatch.setattr(ex, "SimNIBS46RemeshAdapter", Fake)
    monkeypatch.setattr(
        ex,
        "electrode_centres",
        lambda run: {
            name: [1, 2, 3] for pair in run["electrode_names"].values() for name in pair
        },
    )
    monkeypatch.setattr(
        ex,
        "load_native_element_field",
        lambda *args: SimpleNamespace(
            values=np.array([0.3]), tetra_tags=np.array([2]), geometry_sha256="geometry"
        ),
    )
    ex.run_task(study, "charm", 0)
    ex.run_task(study, "mesh_1", 0)
    ex.run_task(study, "mesh_1", 0)
    assert len(calls) == 1
    assert calls[0]["expected_simnibs_version"] == "4.6.0"
    assert calls[0]["label_path"] != calls[0]["mesh_path"]
    sims = [ex.run_task(study, "simulation_1", i) for i in range(2)]
    assert sims[0]["source_mesh_sha256"] == sims[1]["source_mesh_sha256"]
    assert [s["target"] for s in sims] == list(montages())
    assert set(sims[1]["electrode_centres_mm"]) == {"F1", "F2", "C3", "CP3"}
    task = tasks(manifest["subjects"])["simulation"][1]
    log = ex.output_file(study, manifest, "simulation", task, "solver.log")
    assert log.read_text().count("synthetic calibration warning") == 2
    calls[0]["mesh_path"].write_text("changed")
    with pytest.raises(ValueError, match="Checksum"):
        ex.run_task(study, "simulation_1", 1)
    report = ex.status(study)
    assert not report["complete"]
    assert report["missing_counts"]["simulation"] == 4798
    assert report["invalid"]
    with pytest.raises(ValueError, match="incomplete"):
        ex.validate(study)
    monkeypatch.setattr(analysis, "prepared", ex.prepared)
    with pytest.raises(ValueError, match="incomplete"):
        analysis.analyse(study)
    with (study.root / "failures.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["stage"] == "mesh" and "Checksum" in row["error"] for row in rows)
    assert any(
        row["stage"] == "simulation" and row["error"] == "missing" for row in rows
    )


def test_missing_native_component_cannot_pass_as_a_complete_simulation(
    tmp_path, monkeypatch
):
    study, manifest = mock_study(tmp_path, monkeypatch)
    task = tasks(manifest["subjects"])["simulation"][0]
    parent = ex.parent("simulation", task)
    mesh = study.output(*parent)

    def build_mesh(out):
        (out / "head.msh").write_text("mesh")
        return {"mesh_sha256": file_hash(out / "head.msh")}

    mesh_record = ex.produce(mesh, {}, build_mesh)
    root = study.output("simulation", task)

    def incomplete(out):
        ti = out / "TI.msh"
        ti.write_text("field")
        return {
            "target": task.target,
            "source_mesh_sha256": mesh_record["metadata"]["mesh_sha256"],
            "ti": ti.name,
            "ti_sha256": file_hash(ti),
        }

    ex.produce(root, ex.identity(study, manifest, "simulation", task), incomplete)
    with pytest.raises(ValueError, match="native"):
        ex.result(study, manifest, "simulation", task)


def test_full_validation_fails_if_one_native_result_missing(tmp_path, monkeypatch):
    study, manifest = mock_study(tmp_path, monkeypatch)
    plan = tasks(manifest["subjects"])
    for stage, units in plan.items():
        for unit in units:
            root = study.output(stage, unit)
            root.mkdir(parents=True)
            (root / "complete.json").write_text("synthetic")
    calls = []

    def verified(study, manifest, stage, task, *, verify_outputs):
        assert verify_outputs
        calls.append((stage, task.key))
        return {"sha256": str(task.key)}

    monkeypatch.setattr(ex, "result", verified)
    assert ex.validate(study)["simulations"] == 4800
    assert len(calls) == 7440
    assert ex.status(study)["validation_record"]
    (tmp_path / "validated.json").write_text("{}")
    assert not ex.status(study)["validation_record"]
    (study.output("simulation", plan["simulation"][-1]) / "complete.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        ex.validate(study)
    assert not (tmp_path / "validated.json").exists()


def test_charm_keeps_temporary_mesh_and_aligned_t2(tmp_path, monkeypatch):
    import nibabel as nib
    from defacing_experiment.ixi_study.study import file_hash

    study, manifest = mock_study(tmp_path, monkeypatch)
    head = tasks(manifest["subjects"])["charm"][0]
    t1 = tmp_path / "t1.nii.gz"
    t2 = tmp_path / "t2.nii.gz"
    array = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    for path in (t1, t2):
        nib.save(nib.Nifti1Image(array, np.eye(4)), path)
    monkeypatch.setattr(ex, "head_inputs", lambda *args: [t1, t2])
    monkeypatch.setattr(
        ex,
        "eeg_positions",
        lambda *a: {
            n: np.ones(3) for n in ("F1", "F2", "C3", "CP3", "F8", "P8", "T7", "P7")
        },
    )

    def fake(cmd, **kwargs):
        assert cmd == ["charm", "head", str(t1), str(t2), "--skipregisterT2"]
        for name in (ex.SETTINGS, ex.TEMPORARY, ex.CAP, *ex.REGISTRATIONS):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        manifest["runtime"]["charm_ini_sha256"] = file_hash(tmp_path / ex.SETTINGS)
        nib.save(nib.Nifti1Image(array, np.eye(4)), tmp_path / "m2m_head/T2_reg.nii.gz")
        (tmp_path / ex.LABEL).parent.mkdir()
        nib.save(nib.Nifti1Image(array, np.eye(4)), tmp_path / ex.LABEL)

    monkeypatch.setattr(ex.subprocess, "run", fake)
    record = ex.build_head(study, manifest, head, tmp_path)
    assert record["label_sha256"] == file_hash(tmp_path / ex.LABEL)
    assert (tmp_path / ex.TEMPORARY).exists()
