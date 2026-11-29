import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "charm_mesh_campaign"
sys.path.insert(0, str(ROOT))


CANONICAL_REPEATABILITY_SUBJECTS = (
    "sub-CC110174",
    "sub-CC121144",
    "sub-CC310407",
    "sub-CC320616",
    "sub-CC420071",
    "sub-CC410432",
    "sub-CC510415",
    "sub-CC520127",
    "sub-CC610631",
    "sub-CC720941",
)


def test_uncorrected_v401_example_is_locked_to_repeatability_10():
    from charm_mesh_campaign.config import load_campaign_config

    config = load_campaign_config(PACKAGE / "configs/uncorrected_v401.example.json")

    assert config.campaign_id == "repeatability-10-uncorrected-charm-v401"
    assert config.input.segmentation_version == "4.0.1"
    assert config.software.expected_version == "4.0.1"
    assert config.software.module == "SimNIBS/4.0.1-foss-2023a"
    assert config.execution.expected_tasks == 10
    assert config.execution.max_concurrent == 10
    assert config.input.required_subject_ids == CANONICAL_REPEATABILITY_SUBJECTS
    assert config.input.manifest == Path(
        "/mnt/parscratch/users/cop23bi/"
        "charm_segmentations_corrected_v4_csf7_open3_lcc_no_blood/"
        "campaign/cleanup_manifest.tsv"
    )
    assert config.input.ready_status == "ready"
    assert config.input.columns.label_path == "source_map"
    assert config.input.columns.label_sha256 == "source_sha256"
    assert config.input.columns.label_bytes == "source_bytes"
    assert "uncorrected" in str(config.output.root)
    assert "corrected" not in str(config.output.root).replace("uncorrected", "")
    assert config.output.root != config.input.manifest.parent
    assert "end_to_end_repeatability" in str(config.output.root)
    assert "canonical_10" in str(config.output.root)


def test_documentation_keeps_submission_explicitly_gated_and_scope_locked():
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")

    assert "exactly 10" in readme.lower()
    assert "canonical" in readme.lower()
    assert "652 meshes" not in readme.lower()
    assert "submit --config" in readme
    assert "submit --config configs/uncorrected_v401.example.json --submit" in readme
    assert "does not run segmentation" in readme.lower()
    assert "one mesh per" in readme.lower()
