"""Append-only attempts with one checksum-bound completion record per task."""

from contextlib import contextmanager
import fcntl

from CamCan_Experiment.charm_segmentation_batch.mesh_collected_segmentations import (
    write_json_atomic,
)

from .study import digest, hashes, read_json, verify_files


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Concurrent operation at {path}") from exc
        yield


def attempt_path(root, receipt):
    return root / "attempts" / f"attempt_{receipt['attempt']:03d}"


def checked(root, inputs=None, *, verify_outputs=True):
    path = root / "complete.json"
    if not path.is_file():
        raise ValueError(f"Missing completion record {path}")
    receipt = read_json(path)
    if receipt.pop("sha256") != digest(receipt) or not receipt["outputs"]:
        raise ValueError(f"Invalid record {path}")
    if inputs is not None and receipt["inputs"] != inputs:
        raise ValueError(f"Changed inputs for {root}")
    if verify_outputs:
        verify_files(attempt_path(root, receipt), receipt["outputs"])
    return {**receipt, "sha256": digest(receipt)}


def produce(root, inputs, action):
    with lock(root / ".lock"):
        if (root / "complete.json").exists():
            return checked(root, inputs)
        attempts = root / "attempts"
        attempts.mkdir(exist_ok=True)
        number = (
            max((int(p.name[8:]) for p in attempts.glob("attempt_*")), default=0) + 1
        )
        directory = attempt_path(root, {"attempt": number})
        directory.mkdir()
        write_json_atomic(directory / "started.json", {"inputs": inputs})
        try:
            metadata = action(directory)
            paths = [
                p
                for p in directory.rglob("*")
                if p.is_file()
                and p.stat().st_size
                and p.name != "started.json"
                and not p.is_symlink()
            ]
            if not paths:
                raise ValueError(f"No outputs in {directory}")
            receipt = {
                "attempt": number,
                "inputs": inputs,
                "outputs": hashes(directory, paths),
                "metadata": metadata,
            }
            receipt["sha256"] = digest(receipt)
            write_json_atomic(root / "complete.json", receipt)
            return receipt
        except BaseException as exc:
            write_json_atomic(
                directory / "failure.json",
                {"error": str(exc), "type": type(exc).__name__},
            )
            raise


def artifact(root, record, name):
    if name not in record["outputs"]:
        raise ValueError(f"Unrecorded output {name} in {root}")
    return attempt_path(root, record) / name
