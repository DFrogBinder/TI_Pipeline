"""SimNIBS 4.6 existing-mesh solver adapter.

The fixed branch calls :func:`simnibs.simulation.fem.tdcs` directly on an
electrode-augmented cache.  It deliberately exposes no electrode-placement
operation in that code path.
"""

from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Mapping

import numpy as np

from .precision import require_float64
from .inventory import sha256_file


HEAD_VOLUME_TAGS = np.arange(1, 100, dtype=np.int64)
BRAIN_VOLUME_TAGS = np.asarray([1, 2, 3], dtype=np.int64)
V3_CAMCAN_TISSUE_CONDUCTIVITIES = {
    "WM": 0.126,
    "GM": 0.276,
    "CSF": 1.65,
    "Skull": 0.01,
    "Scalp": 0.465,
    "Eye": 0.5,
    "Muscle": 0.16,
}
V3_ELECTRODE_STIMULATION_SURFACE_TAGS = (2101, 2102)
V3_ELECTRODE_VOLUME_TAGS = (501, 502)


def grossman_max_ti(e1_original: np.ndarray, e2_original: np.ndarray) -> np.ndarray:
    """Return the maximal TI envelope used by the established v3 runner."""

    e1_source = require_float64(e1_original, "pair-1 E field")
    e2_source = require_float64(e2_original, "pair-2 E field")
    if (
        e1_source.shape != e2_source.shape
        or e1_source.ndim != 2
        or e1_source.shape[1] != 3
    ):
        raise ValueError("Pair E fields must have matching N x 3 float64 arrays")
    e1 = e1_source.copy()
    e2 = e2_source.copy()
    swap = np.linalg.norm(e2, axis=1) > np.linalg.norm(e1, axis=1)
    e1[swap] = e2[swap]
    e2[swap] = e1_source[swap]
    oppose = np.sum(e1 * e2, axis=1) < 0
    e2[oppose] = -e2[oppose]
    norm1 = np.linalg.norm(e1, axis=1)
    norm2 = np.linalg.norm(e2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_alpha = np.sum(e1 * e2, axis=1) / (norm1 * norm2)
        envelope = (
            2.0
            * np.linalg.norm(np.cross(e2, e1 - e2), axis=1)
            / np.linalg.norm(e1 - e2, axis=1)
        )
    aligned = norm2 <= norm1 * cos_alpha
    envelope[aligned] = 2.0 * norm2[aligned]
    envelope[(norm1 == 0.0) & (norm2 == 0.0)] = 0.0
    return require_float64(envelope, "TImax field")


def _run_command(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


class CorrectedCharmHeadBuilder:
    """Build one fresh CHARM mesh after replacing its label map with the correction."""

    def __init__(
        self,
        *,
        subject: str,
        t1_path: Path,
        t2_path: Path,
        workspace: Path,
        command_runner: Callable[[list[str], Path], None] = _run_command,
    ) -> None:
        self.subject = subject
        self.t1_path = t1_path
        self.t2_path = t2_path
        self.workspace = workspace
        self.command_runner = command_runner

    @property
    def eeg_cap_path(self) -> Path:
        return (
            self.workspace
            / f"m2m_{self.subject}"
            / "eeg_positions"
            / "EEG10-10_UI_Jurak_2007.csv"
        )

    def __call__(self, corrected_segmentation: Path, output: Path) -> Path:
        import nibabel as nib

        for path in (self.t1_path, self.t2_path, corrected_segmentation):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"Missing or unsafe CHARM input: {path}")
        if self.workspace.is_symlink():
            raise ValueError(
                f"Refusing symbolic-link CHARM workspace: {self.workspace}"
            )
        if self.workspace.exists() and any(self.workspace.iterdir()):
            raise RuntimeError(
                f"Refusing to reuse non-empty remesh workspace: {self.workspace}"
            )
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.command_runner(
            [
                "charm",
                self.subject,
                str(self.t1_path),
                str(self.t2_path),
                "--forcerun",
                "--forceqform",
            ],
            self.workspace,
        )
        m2m = self.workspace / f"m2m_{self.subject}"
        label_path = m2m / "label_prep" / "tissue_labeling_upsampled.nii.gz"
        if not label_path.is_file():
            raise FileNotFoundError(f"CHARM initialization did not create {label_path}")
        corrected = nib.load(str(corrected_segmentation))
        initialized = nib.load(str(label_path))
        if corrected.shape != initialized.shape or not np.allclose(
            corrected.affine, initialized.affine, atol=1e-5
        ):
            raise ValueError(
                "Corrected segmentation grid differs from the initialized CHARM label grid"
            )
        values = np.asarray(corrected.dataobj, dtype=np.float64)
        if not np.isfinite(values).all() or not np.allclose(values, np.rint(values)):
            raise ValueError(
                "Corrected segmentation must contain finite integer labels"
            )
        header = initialized.header.copy()
        header.set_data_dtype(np.uint16)
        nib.save(
            nib.Nifti1Image(
                np.rint(values).astype(np.uint16), initialized.affine, header
            ),
            str(label_path),
        )
        self.command_runner(["charm", self.subject, "--mesh"], self.workspace)
        generated = m2m / f"{self.subject}.msh"
        if not generated.is_file() or generated.stat().st_size == 0:
            raise FileNotFoundError(f"CHARM did not create the head mesh: {generated}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated, output)
        return output


class FixedLabelMeshBuilder:
    """Mesh one approved label map directly with SimNIBS `meshmesh`."""

    def __init__(
        self,
        *,
        subject: str,
        scaffold_manifest: Path,
        workspace: Path,
        nthreads: int = 8,
        command_runner: Callable[[list[str], Path], None] = _run_command,
    ) -> None:
        self.subject = subject
        self.scaffold_manifest = scaffold_manifest
        self.workspace = workspace
        self.nthreads = int(nthreads)
        self.command_runner = command_runner
        if self.nthreads < 1:
            raise ValueError("meshmesh nthreads must be positive")
        receipt = json.loads(scaffold_manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema_version") != 3
            or receipt.get("status") != "ready"
            or receipt.get("subject") != subject
            or receipt.get("simnibs_version") != "4.6.0"
            or receipt.get("segmentation_policy") != "reuse_approved_corrected_maps"
            or receipt.get("segmentation_source_version") != "4.0.1"
            or receipt.get("generated_segmentation_authoritative") is not False
            or receipt.get("generated_segmentation_role")
            != "bootstrap_only_replaced_before_meshing"
            or receipt.get("eeg_cap_geometry_policy")
            != "generated_after_corrected_label_install"
            or receipt.get("eeg_cap_generation_label_sha256")
            != receipt.get("authoritative_meshing_label_sha256")
            or receipt.get("installed_corrected_label_sha256")
            != receipt.get("authoritative_meshing_label_sha256")
            or receipt.get("temporary_mesh_removed") is not True
            or receipt.get("corrected_label_validation_role")
            != "temporary_charm_mesh_removed_not_simulated"
            or not isinstance(receipt.get("required_electrodes"), list)
            or not receipt.get("required_electrodes")
            or receipt.get("source_outputs_modified") is not False
        ):
            raise ValueError(f"Invalid SimNIBS 4.6 scaffold: {scaffold_manifest}")
        installed_label = Path(str(receipt.get("installed_corrected_label", "")))
        temporary_mesh = Path(str(receipt.get("temporary_mesh_path", "")))
        if (
            not installed_label.is_file()
            or installed_label.is_symlink()
            or sha256_file(installed_label)
            != receipt.get("installed_corrected_label_sha256")
            or temporary_mesh.exists()
            or temporary_mesh.is_symlink()
        ):
            raise ValueError(f"Invalid SimNIBS 4.6 scaffold: {scaffold_manifest}")
        eeg_cap = Path(str(receipt.get("eeg_cap", "")))
        with eeg_cap.open("r", encoding="utf-8", newline="") as handle:
            cap_names = {row[-1].strip() for row in csv.reader(handle) if row}
        if not set(map(str, receipt["required_electrodes"])).issubset(cap_names):
            raise ValueError(
                f"Scaffold EEG cap lacks required electrodes: {scaffold_manifest}"
            )
        self._receipt = receipt
        self.provenance: dict[str, object] = {
            "meshing_backend": "meshmesh",
            "settings_policy": "installation_charm_ini",
            "segmentation_rerun": False,
            "scaffold_manifest": str(self.scaffold_manifest.resolve()),
            "scaffold_manifest_sha256": sha256_file(self.scaffold_manifest),
            "authoritative_meshing_label": str(receipt["authoritative_meshing_label"]),
            "authoritative_meshing_label_sha256": str(
                receipt["authoritative_meshing_label_sha256"]
            ),
            "nthreads": self.nthreads,
        }

    @property
    def eeg_cap_path(self) -> Path:
        path = Path(str(self._receipt["eeg_cap"]))
        if (
            not path.is_file()
            or path.is_symlink()
            or sha256_file(path) != self._receipt["eeg_cap_sha256"]
        ):
            raise ValueError(f"Scaffold EEG cap changed: {path}")
        return path

    def __call__(self, corrected_segmentation: Path, output: Path) -> Path:
        expected_path = Path(
            str(self._receipt["authoritative_meshing_label"])
        ).resolve()
        expected_hash = str(self._receipt["authoritative_meshing_label_sha256"])
        if (
            not corrected_segmentation.is_file()
            or corrected_segmentation.is_symlink()
            or corrected_segmentation.resolve() != expected_path
            or sha256_file(corrected_segmentation) != expected_hash
        ):
            raise ValueError(
                f"Meshing label differs from the scaffold contract: {corrected_segmentation}"
            )
        workspace = self.workspace
        if (
            output.parent.name.startswith("attempt_")
            and output.parent.parent.name == "attempts"
        ):
            workspace = workspace / output.parent.name
        if workspace.is_symlink():
            raise RuntimeError(f"meshmesh workspace cannot be a symlink: {workspace}")
        if workspace.exists() and any(workspace.iterdir()):
            raise RuntimeError(f"Refusing to reuse meshmesh workspace: {workspace}")
        workspace.mkdir(parents=True, exist_ok=True)
        generated = workspace / f"{self.subject}.msh"
        command = [
            "meshmesh",
            str(corrected_segmentation),
            str(generated),
            "--nthreads",
            str(self.nthreads),
        ]
        self.command_runner(command, workspace)
        if not generated.is_file() or generated.stat().st_size <= 0:
            raise FileNotFoundError(f"meshmesh did not create a mesh: {generated}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(generated), str(output))
        self.provenance = {
            **self.provenance,
            "command": command,
            "workspace": str(workspace.resolve()),
        }
        return output


class SimNIBS46Adapter:
    version = "4.6.0"

    def __init__(
        self,
        *,
        fem_module: Any = None,
        mesh_io_module: Any = None,
        ti_function: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if fem_module is None or mesh_io_module is None:
            from simnibs import mesh_io  # type: ignore
            from simnibs.simulation import fem  # type: ignore

            fem_module = fem
            mesh_io_module = mesh_io
        self.fem = fem_module
        self.mesh_io = mesh_io_module
        self.ti_function = ti_function

    @staticmethod
    def _hash_array(digest: Any, label: str, value: object) -> None:
        array = np.ascontiguousarray(value)
        digest.update(label.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())

    def geometry_sha256(self, path: Path) -> str:
        mesh = self.mesh_io.read_msh(str(path))
        digest = hashlib.sha256()
        self._hash_array(
            digest, "nodes", np.asarray(mesh.nodes.node_coord, dtype="<f8")
        )
        for label in ("elm_type", "node_number_list", "tag1", "tag2"):
            value = getattr(mesh.elm, label)
            self._hash_array(digest, label, np.asarray(value, dtype="<i8"))
        return digest.hexdigest()

    def strip_result_fields(self, source: Path, output: Path) -> Path:
        mesh = deepcopy(self.mesh_io.read_msh(str(source)))
        mesh.elmdata = []
        mesh.nodedata = []
        output.parent.mkdir(parents=True, exist_ok=True)
        self.mesh_io.write_msh(mesh, str(output))
        return output

    def _element_data(self, values: np.ndarray, mesh: object) -> object:
        return self.mesh_io.ElementData(
            values, name="conductivity", mesh=mesh
        )

    def solve_existing_mesh(self, geometry: Path, output: Path, metadata: dict) -> Path:
        mesh = self.mesh_io.read_msh(str(geometry))
        conductivity_by_tag = {
            int(tag): float(value)
            for tag, value in metadata["conductivity_by_tag"].items()
        }
        conductivities = np.asarray(
            [conductivity_by_tag.get(int(tag), 0.0) for tag in mesh.elm.tag1],
            dtype=np.float64,
        )
        cond = self._element_data(conductivities, mesh)
        tdcs_parameters = inspect.signature(self.fem.tdcs).parameters
        tdcs_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in tdcs_parameters.values()
        )
        tdcs_kwargs: dict[str, object] = {}
        if "n_workers" in tdcs_parameters or tdcs_var_kwargs:
            tdcs_kwargs["n_workers"] = int(metadata.get("n_workers", 1))
        if "units" in tdcs_parameters or tdcs_var_kwargs:
            tdcs_kwargs["units"] = "mm"
        if "solver_options" in tdcs_parameters or tdcs_var_kwargs:
            tdcs_kwargs["solver_options"] = metadata.get("solver_options")
        potential = self.fem.tdcs(
            mesh,
            cond,
            list(metadata["currents_a"]),
            list(metadata["electrode_surface_tags"]),
            **tdcs_kwargs,
        )
        calc_parameters = inspect.signature(self.fem.calc_fields).parameters
        calc_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in calc_parameters.values()
        )
        calc_kwargs: dict[str, object] = {"cond": cond}
        if "units" in calc_parameters or calc_var_kwargs:
            calc_kwargs["units"] = "mm"
        result = self.fem.calc_fields(potential, "E", **calc_kwargs)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.mesh_io.write_msh(result, str(output))
        return output

    def combine_ti(self, pair1: Path, pair2: Path, output: Path) -> Path:
        first = self.mesh_io.read_msh(str(pair1)).crop_mesh(tags=HEAD_VOLUME_TAGS)
        second = self.mesh_io.read_msh(str(pair2)).crop_mesh(tags=HEAD_VOLUME_TAGS)
        for label in ("elm_type", "tag1", "tag2"):
            if not np.array_equal(
                getattr(first.elm, label), getattr(second.elm, label)
            ):
                raise ValueError(
                    f"Pair head-volume element geometry differs after electrode removal: {label}"
                )
        first_nodes = np.asarray(first.nodes.node_coord)
        second_nodes = np.asarray(second.nodes.node_coord)
        if first_nodes.shape != second_nodes.shape:
            raise ValueError(
                "Pair head-volume node counts differ after electrode removal"
            )
        brain_tetrahedra = (np.asarray(first.elm.elm_type) == 4) & np.isin(
            np.asarray(first.elm.tag1), BRAIN_VOLUME_TAGS
        )
        if not np.any(brain_tetrahedra):
            raise ValueError("Pair head-volume meshes contain no brain tetrahedra")
        first_connectivity = np.asarray(first.elm.node_number_list)
        second_connectivity = np.asarray(second.elm.node_number_list)
        first_brain_connectivity = first_connectivity[brain_tetrahedra, :4]
        second_brain_connectivity = second_connectivity[brain_tetrahedra, :4]
        # Pair-specific electrode placement can locally remesh scalp tetrahedra.
        # The TI outcomes analysed here are brain fields, so require exact
        # connectivity and coordinates for WM, GM and CSF tetrahedra while
        # retaining global element-type and tissue-tag row correspondence.
        if not np.array_equal(first_brain_connectivity, second_brain_connectivity):
            raise ValueError(
                "Pair brain-volume element connectivity differs after electrode removal"
            )
        brain_nodes = np.unique(first_brain_connectivity)
        if np.any(brain_nodes < 1) or np.any(brain_nodes > len(first_nodes)):
            raise ValueError(
                "Pair head-volume meshes contain invalid brain connectivity"
            )
        brain_indices = brain_nodes - 1
        if not np.array_equal(first_nodes[brain_indices], second_nodes[brain_indices]):
            raise ValueError(
                "Pair brain-volume node geometry differs after electrode removal"
            )
        e1 = require_float64(first.field["E"].value, "pair-1 E field")
        e2 = require_float64(second.field["E"].value, "pair-2 E field")
        if e1.shape != e2.shape or e1.ndim != 2 or e1.shape[1] != 3:
            raise ValueError("Pair E fields must have matching N x 3 float64 arrays")
        ti_function = self.ti_function
        if ti_function is None:
            from simnibs.utils.TI_utils import get_maxTI  # type: ignore

            ti_function = get_maxTI
        ti_values = np.asarray(ti_function(e1, e2), dtype=np.float64)
        require_float64(ti_values, "TImax field")
        result = deepcopy(first)
        result.elmdata = []
        result.nodedata = []
        result.add_element_field(ti_values, "TImax")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.mesh_io.write_msh(result, str(output))
        return output


class SimNIBS326Adapter(SimNIBS46Adapter):
    """SimNIBS 3.2.6 existing-mesh adapter with signature-aware kwargs."""

    version = "3.2.6"

    def __init__(
        self,
        *,
        fem_module: Any = None,
        mesh_io_module: Any = None,
        sim_struct_module: Any = None,
        ti_function: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if fem_module is None or mesh_io_module is None:
            from simnibs.simulation import fem  # type: ignore

            try:
                from simnibs import mesh_io, sim_struct  # type: ignore
            except ImportError:
                from simnibs.msh import mesh_io  # type: ignore
                from simnibs.simulation import sim_struct  # type: ignore
            fem_module = fem
            mesh_io_module = mesh_io
            sim_struct_module = sim_struct
        super().__init__(
            fem_module=fem_module,
            mesh_io_module=mesh_io_module,
            ti_function=ti_function or grossman_max_ti,
        )
        self.sim_struct = sim_struct_module

    def _element_data(self, values: np.ndarray, mesh: object) -> object:
        constructor = self.mesh_io.ElementData
        parameters = inspect.signature(constructor).parameters
        kwargs: dict[str, object] = {}
        if "name" in parameters:
            kwargs["name"] = "conductivity"
        elif "field_name" in parameters:
            kwargs["field_name"] = "conductivity"
        if "mesh" in parameters:
            kwargs["mesh"] = mesh
        conductivity = constructor(values, **kwargs)
        if getattr(conductivity, "mesh", None) is None:
            conductivity.mesh = mesh
        return conductivity

    def solver_metadata(
        self,
        source: Path,
        *,
        pair: int,
        stimulation: Mapping[str, object],
    ) -> dict[str, object]:
        """Recover the exact v3 fixed-solver contract from a source mesh.

        This method does not call ``SESSION``, electrode preparation or
        placement.  It replays the conductivity-list settings used by the
        established 3.2.6 runner, then projects them onto the already
        electrode-augmented source mesh with ``cond2elmdata``.
        """

        if pair not in (1, 2):
            raise ValueError(f"Pair must be 1 or 2, observed {pair}")
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f"Missing or unsafe v3 source mesh: {source}")
        pair_config = stimulation.get(f"pair{pair}")
        electrode = stimulation.get("electrode")
        if not isinstance(pair_config, Mapping) or not isinstance(
            electrode, Mapping
        ):
            raise ValueError("V3 stimulation provenance is incomplete")
        anode = str(pair_config.get("anode", "")).strip()
        cathode = str(pair_config.get("cathode", "")).strip()
        current = float(pair_config.get("current_a", np.nan))
        electrode_conductivity = float(electrode.get("conductivity", np.nan))
        if (
            not anode
            or not cathode
            or not np.isfinite(current)
            or current <= 0.0
            or not np.isfinite(electrode_conductivity)
            or electrode_conductivity <= 0.0
        ):
            raise ValueError("V3 stimulation currents or electrodes are invalid")

        mesh = self.mesh_io.read_msh(str(source))
        tags = np.asarray(mesh.elm.tag1, dtype=np.int64)
        element_types = np.asarray(mesh.elm.elm_type, dtype=np.int64)
        if (
            tags.ndim != 1
            or element_types.shape != tags.shape
            or not np.any(element_types == 4)
        ):
            raise ValueError("V3 source mesh lacks a valid tetrahedral inventory")
        tetrahedra = element_types == 4
        electrode_volume_tags = sorted(
            int(tag)
            for tag in np.unique(tags[tetrahedra])
            if 500 < int(tag) < 600
        )
        if electrode_volume_tags != list(V3_ELECTRODE_VOLUME_TAGS):
            raise ValueError(
                "V3 source mesh lacks exactly two electrode volumes "
                f"{list(V3_ELECTRODE_VOLUME_TAGS)}; observed "
                f"{electrode_volume_tags}"
            )
        triangles = element_types == 2
        stimulation_surfaces = sorted(
            int(tag)
            for tag in np.unique(tags[triangles])
            if 2100 < int(tag) < 2200
        )
        if stimulation_surfaces != list(V3_ELECTRODE_STIMULATION_SURFACE_TAGS):
            raise ValueError(
                "V3 source mesh lacks exactly two electrode stimulation surfaces "
                f"{list(V3_ELECTRODE_STIMULATION_SURFACE_TAGS)}; observed "
                f"{stimulation_surfaces}"
            )

        tdcs_type = getattr(self.sim_struct, "TDCSLIST", None)
        if not callable(tdcs_type):
            raise ValueError("SimNIBS 3.2.6 TDCSLIST is unavailable")
        tdcs = tdcs_type()
        tdcs.mesh = mesh
        tdcs.currents = [current, -current]
        overrides = {
            **V3_CAMCAN_TISSUE_CONDUCTIVITIES,
            "Saline": electrode_conductivity,
        }
        runtime_names: list[str] = []
        for conductivity in tdcs.cond:
            name = str(getattr(conductivity, "name", ""))
            if name in overrides:
                conductivity.value = float(overrides[name])
                runtime_names.append(name)
        for tag in V3_ELECTRODE_VOLUME_TAGS:
            index = tag - 1
            if index >= len(tdcs.cond):
                raise ValueError(
                    f"SimNIBS 3.2.6 conductivity list lacks electrode tag {tag}"
                )
            entry = tdcs.cond[index]
            existing = getattr(entry, "value", None)
            if existing is not None and float(existing) != electrode_conductivity:
                raise ValueError(
                    f"Electrode tag {tag} conductivity differs from stimulation provenance"
                )
            entry.value = electrode_conductivity
        cond2elmdata = getattr(tdcs, "cond2elmdata", None)
        if not callable(cond2elmdata):
            raise ValueError("SimNIBS 3.2.6 TDCSLIST.cond2elmdata is unavailable")
        conductivity = cond2elmdata(mesh)
        conductivity_values = require_float64(
            conductivity.value, "v3 source-mesh conductivity"
        )
        if conductivity_values.shape != tags.shape:
            raise ValueError("V3 source-mesh conductivity does not cover every element")
        volume_values = conductivity_values[tetrahedra]
        if not np.isfinite(volume_values).all() or np.any(volume_values < 0.0):
            raise ValueError("V3 tetrahedral conductivities must be finite and non-negative")
        conductivity_by_tag: dict[str, float] = {}
        for tag in np.unique(tags[tetrahedra]):
            values = conductivity_values[tetrahedra & (tags == tag)]
            unique = np.unique(values)
            if len(unique) != 1:
                raise ValueError(f"Conductivity varies within element tag {int(tag)}")
            value = float(unique[0])
            if value != 0.0:
                conductivity_by_tag[str(int(tag))] = value
        if not conductivity_by_tag:
            raise ValueError("V3 source mesh has no conductive tetrahedral tags")
        return {
            "pair": pair,
            "currents_a": list(tdcs.currents),
            "conductivity_by_tag": conductivity_by_tag,
            "electrode_surface_tags": stimulation_surfaces,
            "electrode_names": [anode, cathode],
            "solver_options": getattr(tdcs, "solver_options", None),
            "n_workers": 8,
            "conductivity_runtime_names": sorted(runtime_names),
            "electrode_placement_invoked": False,
        }


class SimNIBS46RemeshAdapter(SimNIBS46Adapter):
    """Place each SimNIBS 4.x montage pair, then solve its augmented mesh.

    The historical class name is retained for backward compatibility. Its
    default runtime remains 4.6.0; propagation campaigns may bind another
    explicit SimNIBS 4.x version after preflight verifies the environment.
    """

    def __init__(
        self,
        *,
        stimulation: Any,
        head_builder: Callable[[Path, Path], Path],
        fem_module: Any = None,
        mesh_io_module: Any = None,
        sim_struct_module: Any = None,
        eeg_cap_path: Path | None = None,
        n_workers: int = 8,
        simnibs_version: str = "4.6.0",
        conductivity_overrides_by_name: dict[str, float] | None = None,
        conductivity_aliases: dict[str, tuple[str, ...]] | None = None,
        require_all_conductivity_overrides: bool = False,
    ) -> None:
        super().__init__(fem_module=fem_module, mesh_io_module=mesh_io_module)
        if sim_struct_module is None:
            from simnibs.simulation import sim_struct  # type: ignore

            sim_struct_module = sim_struct
        self.sim_struct = sim_struct_module
        self.stimulation = stimulation
        self.head_builder = head_builder
        self.n_workers = int(n_workers)
        if self.n_workers < 1:
            raise ValueError("n_workers must be positive")
        version = str(simnibs_version).strip()
        if not version.startswith("4."):
            raise ValueError("SimNIBS4 remesh adapter requires a 4.x runtime")
        self.version = version
        self.eeg_cap_path = eeg_cap_path
        self.conductivity_overrides_by_name = {
            str(name): float(value)
            for name, value in (conductivity_overrides_by_name or {}).items()
        }
        folded_names = [name.casefold() for name in self.conductivity_overrides_by_name]
        if len(folded_names) != len(set(folded_names)):
            raise ValueError("conductivity override names differ only by case")
        if any(value <= 0 for value in self.conductivity_overrides_by_name.values()):
            raise ValueError("conductivity overrides must be positive")
        raw_aliases = conductivity_aliases or {
            name: (name,) for name in self.conductivity_overrides_by_name
        }
        if set(raw_aliases) != set(self.conductivity_overrides_by_name):
            raise ValueError(
                "conductivity alias keys must match conductivity override names"
            )
        self.conductivity_aliases: dict[str, tuple[str, ...]] = {}
        claimed_aliases: dict[str, str] = {}
        for configured_name, values in raw_aliases.items():
            aliases = tuple(str(value).strip() for value in values)
            if not aliases or any(not value for value in aliases):
                raise ValueError("conductivity aliases must be non-empty")
            if len({value.casefold() for value in aliases}) != len(aliases):
                raise ValueError("conductivity aliases contain duplicates")
            for alias in aliases:
                folded = alias.casefold()
                owner = claimed_aliases.get(folded)
                if owner is not None and owner != configured_name:
                    raise ValueError(
                        f"conductivity alias {alias!r} is shared by multiple overrides"
                    )
                claimed_aliases[folded] = configured_name
            self.conductivity_aliases[configured_name] = aliases
        self.require_all_conductivity_overrides = bool(
            require_all_conductivity_overrides
        )
        self._metadata_by_pair: dict[int, dict[str, object]] = {}
        self._pair_by_geometry: dict[str, int] = {}

    def rebuild_head(self, segmentation: Path, output: Path) -> Path:
        result = self.head_builder(segmentation, output)
        if result != output or not output.is_file():
            raise RuntimeError(
                f"Head builder did not create the requested mesh: {output}"
            )
        return result

    def head_mesh_metadata(self) -> dict[str, object]:
        value = getattr(self.head_builder, "provenance", {})
        return dict(value) if isinstance(value, dict) else {}

    def _pair(self, pair: int) -> Any:
        if pair == 1:
            return self.stimulation.pair1
        if pair == 2:
            return self.stimulation.pair2
        raise ValueError(f"Pair must be 1 or 2, observed {pair}")

    def construct_electrode_geometry(
        self,
        head_mesh: Path,
        *,
        pair: int,
        target: str,
        output: Path,
        seed: int | None,
    ) -> Path:
        if seed is not None:
            raise ValueError("V2 remesh electrode placement must be unseeded")
        montage = self._pair(pair)
        tdcs = self.sim_struct.TDCSLIST()
        tdcs.mesh = self.mesh_io.read_msh(str(head_mesh))
        if any(isinstance(value, str) for value in (montage.anode, montage.cathode)):
            if self.eeg_cap_path is None or not self.eeg_cap_path.is_file():
                raise FileNotFoundError(
                    "String electrode positions require the generated CHARM EEG cap"
                )
            tdcs.eeg_cap = str(self.eeg_cap_path)
        tdcs.currents = [float(montage.current_a), -float(montage.current_a)]
        matched_overrides: set[str] = set()
        runtime_aliases = {
            alias.casefold(): configured
            for configured, aliases in self.conductivity_aliases.items()
            for alias in aliases
        }
        runtime_names_by_configured = {
            configured: [] for configured in self.conductivity_overrides_by_name
        }
        for conductivity in tdcs.cond:
            raw_name = getattr(conductivity, "name", None)
            name = str(raw_name) if raw_name is not None else ""
            configured_name = runtime_aliases.get(name.casefold())
            if configured_name is not None:
                conductivity.value = self.conductivity_overrides_by_name[
                    configured_name
                ]
                matched_overrides.add(configured_name)
                runtime_names_by_configured[configured_name].append(name)
            elif name.casefold() == "electrode":
                conductivity.value = float(self.stimulation.electrode_conductivity)
        missing_overrides = set(self.conductivity_overrides_by_name) - matched_overrides
        if self.require_all_conductivity_overrides and missing_overrides:
            raise ValueError(
                "SimNIBS runtime lacks configured conductivity name(s): "
                + ", ".join(sorted(missing_overrides))
            )
        for channel, centre in ((1, montage.anode), (2, montage.cathode)):
            electrode = tdcs.add_electrode()
            electrode.channelnr = channel
            electrode.centre = centre
            electrode.shape = self.stimulation.electrode_shape
            electrode.dimensions = [
                float(self.stimulation.electrode_radius_mm) * 2.0,
                float(self.stimulation.electrode_radius_mm) * 2.0,
            ]
            electrode.thickness = float(self.stimulation.electrode_thickness_mm)
            electrode.mesh_element_size = 0.1
        tdcs._prepare()
        placed_mesh, surfaces = tdcs._place_electrodes()
        surface_tags = [int(value) for value in np.unique(surfaces)]
        if len(surface_tags) != 2:
            raise ValueError(
                f"Pair {pair} placement returned {len(surface_tags)} surface tags"
            )
        conductivity = tdcs.cond2elmdata(placed_mesh)
        conductivity_values = require_float64(
            conductivity.value, "placed-mesh conductivity"
        )
        element_tags = np.asarray(placed_mesh.elm.tag1, dtype=np.int64)
        element_types = np.asarray(placed_mesh.elm.elm_type, dtype=np.int64)
        if (
            conductivity_values.shape != element_tags.shape
            or element_types.shape != element_tags.shape
        ):
            raise ValueError("Placed-mesh conductivity does not cover every element")
        tetrahedra = element_types == 4
        if not np.any(tetrahedra):
            raise ValueError("Placed mesh contains no tetrahedra")
        conductivity_by_tag: dict[str, float] = {}
        # SimNIBS projects adjacent volume values onto surface triangles, so a
        # surface tag can legitimately contain several conductivity values.
        # The FEM conductivity contract and this tag map are volume-only.
        for tag in np.unique(element_tags[tetrahedra]):
            values = conductivity_values[tetrahedra & (element_tags == tag)]
            unique = np.unique(values)
            if len(unique) != 1:
                raise ValueError(f"Conductivity varies within element tag {int(tag)}")
            value = float(unique[0])
            if value != 0.0:
                conductivity_by_tag[str(int(tag))] = value
        output.parent.mkdir(parents=True, exist_ok=True)
        self.mesh_io.write_msh(placed_mesh, str(output))
        metadata: dict[str, object] = {
            "pair": pair,
            "target": target,
            "currents_a": list(tdcs.currents),
            "conductivity_by_tag": conductivity_by_tag,
            "electrode_surface_tags": surface_tags,
            "electrode_names": [str(montage.anode), str(montage.cathode)],
            "solver_options": getattr(tdcs, "solver_options", None),
            "n_workers": self.n_workers,
            "placement_seed": None,
            "conductivity_overrides_by_name": dict(self.conductivity_overrides_by_name),
            "conductivity_aliases": {
                key: list(value) for key, value in self.conductivity_aliases.items()
            },
            "conductivity_runtime_names_by_configured_name": (
                runtime_names_by_configured
            ),
            "missing_conductivity_overrides": sorted(missing_overrides),
        }
        self._metadata_by_pair[pair] = metadata
        self._pair_by_geometry[str(output.resolve())] = pair
        return output

    def geometry_metadata(self, pair: int) -> dict[str, object]:
        try:
            return dict(self._metadata_by_pair[pair])
        except KeyError as error:
            raise ValueError(
                f"No placed geometry metadata recorded for pair {pair}"
            ) from error

    def solve_component(self, geometry: Path, output: Path) -> Path:
        try:
            pair = self._pair_by_geometry[str(geometry.resolve())]
        except KeyError as error:
            raise ValueError(
                f"Geometry was not placed by this adapter: {geometry}"
            ) from error
        return self.solve_existing_mesh(geometry, output, self.geometry_metadata(pair))
