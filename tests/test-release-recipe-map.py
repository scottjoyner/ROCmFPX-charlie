"""Hermite checks for scripts/check-release-recipe-map.py.

Each case runs a copy of the checker against throwaway map/catalog inputs, so a
test never reads or modifies the real docs/recipes data.
"""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check-release-recipe-map.py"

FIELDS = [
    "hf_repo",
    "artifact",
    "implementation_family",
    "topology",
    "release_recipe_label",
    "internal_recipe_id",
]

ACE = "jcbtc/chadrock-35b-ace-saber-rocmfp4-mtp"
CODER = "jcbtc/chadrock3.6-27b-coder-rocmfp4-mtp"

# Both mixed repositories have exactly two artifacts so the baseline satisfies
# every rule and each test can perturb just one rule.
BASE_ROWS = [
    (ACE, "ace-lean.gguf", "qwen35moe", "moe", "ROCmFP4 Strix Lean", "rocmfp4.qwen35.moe.strix-lean.v1"),
    (ACE, "ace-moe-quality.gguf", "qwen35moe", "moe", "ROCmFPX MoEQuality", "rocmfpx.qwen35.moe.moequality.v1"),
    (CODER, "coder-lean.gguf", "qwen35", "dense", "ROCmFP4 Strix Lean", "rocmfp4.qwen35.dense.strix-lean.v1"),
    (CODER, "coder-moe-quality.gguf", "qwen35moe", "moe", "ROCmFPX MoEQuality", "rocmfpx.qwen35.moe.moequality.v1"),
]


def catalog_for(rows):
    """Catalog text mentioning every artifact and recipe ID in rows."""
    entries = []
    for row in rows:
        entries.extend((row[1], row[5]))
    return "\n".join(entries) + "\n"


def make_case(tmp_path, rows=None, *, header=FIELDS, catalog=None):
    """Copy the checker beside throwaway docs/recipes inputs; return its path."""
    if rows is None:
        rows = BASE_ROWS
    if catalog is None:
        catalog = catalog_for(rows)

    scripts = tmp_path / "scripts"
    recipes = tmp_path / "docs" / "recipes"
    scripts.mkdir()
    recipes.mkdir(parents=True)

    copied = scripts / SCRIPT.name
    shutil.copyfile(SCRIPT, copied)

    with (recipes / "release-recipe-map.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)
    (recipes / "README.md").write_text(catalog, encoding="utf-8")
    return copied


def with_field(row_index, field, value):
    rows = [list(row) for row in BASE_ROWS]
    rows[row_index][FIELDS.index(field)] = value
    return rows


def run_check(script):
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)


def failure_of(result):
    assert result.returncode != 0
    assert result.stdout == ""
    return result.stderr.strip()


def test_valid_map_passes(tmp_path):
    result = run_check(make_case(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "release recipe map check passed (4 artifacts)\n"


def test_empty_map_is_rejected(tmp_path):
    message = failure_of(run_check(make_case(tmp_path, [])))
    assert message == "release recipe map check failed: map is empty"


def test_unexpected_columns_are_rejected(tmp_path):
    message = failure_of(run_check(make_case(tmp_path, header=FIELDS[:-1])))
    assert message.startswith("release recipe map check failed: unexpected columns:")


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_fields_are_rejected(tmp_path, field, value):
    message = failure_of(run_check(make_case(tmp_path, with_field(1, field, value))))
    assert message == "release recipe map check failed: line 3 contains an empty field"


def test_duplicate_artifact_mapping_is_rejected(tmp_path):
    message = failure_of(run_check(make_case(tmp_path, BASE_ROWS + [BASE_ROWS[0]])))
    assert message == (
        "release recipe map check failed: duplicate artifact mapping on line 6: "
        "('jcbtc/chadrock-35b-ace-saber-rocmfp4-mtp', 'ace-lean.gguf')"
    )


def test_unknown_implementation_is_rejected(tmp_path):
    rows = with_field(1, "implementation_family", "gemma4")
    message = failure_of(run_check(make_case(tmp_path, rows)))
    assert message == "release recipe map check failed: line 3 has unknown implementation 'gemma4'"


def test_topology_contract_is_enforced(tmp_path):
    rows = with_field(1, "topology", "dense")
    message = failure_of(run_check(make_case(tmp_path, rows)))
    assert message == (
        "release recipe map check failed: line 3 maps 'qwen35moe' to 'dense'; expected 'moe'"
    )


def test_malformed_recipe_id_is_rejected(tmp_path):
    rows = with_field(1, "internal_recipe_id", "rocmfp4.qwen35.moe.strix-lean")
    message = failure_of(run_check(make_case(tmp_path, rows)))
    assert message == (
        "release recipe map check failed: line 3 has malformed recipe ID "
        "'rocmfp4.qwen35.moe.strix-lean'"
    )


def test_recipe_id_topology_must_match_row(tmp_path):
    rows = with_field(1, "internal_recipe_id", "rocmfp4.qwen35.dense.strix-lean.v1")
    message = failure_of(run_check(make_case(tmp_path, rows)))
    assert message == "release recipe map check failed: line 3 recipe ID topology disagrees with its row"


def test_missing_artifact_in_catalog_is_rejected(tmp_path):
    catalog = catalog_for(BASE_ROWS).replace("ace-lean.gguf\n", "", 1)
    message = failure_of(run_check(make_case(tmp_path, catalog=catalog)))
    assert message == "release recipe map check failed: line 2 artifact is missing from the Markdown catalog"


def test_missing_recipe_id_in_catalog_is_rejected(tmp_path):
    catalog = catalog_for(BASE_ROWS).replace("rocmfp4.qwen35.moe.strix-lean.v1\n", "", 1)
    message = failure_of(run_check(make_case(tmp_path, catalog=catalog)))
    assert message == "release recipe map check failed: line 2 recipe ID is missing from the Markdown catalog"


def test_mixed_repository_must_have_two_artifacts(tmp_path):
    rows = BASE_ROWS[:1] + BASE_ROWS[2:]  # drop the second ACE artifact only
    message = failure_of(run_check(make_case(tmp_path, rows)))
    assert message == (
        "release recipe map check failed: mixed repository "
        "'jcbtc/chadrock-35b-ace-saber-rocmfp4-mtp' must map exactly two artifacts"
    )
