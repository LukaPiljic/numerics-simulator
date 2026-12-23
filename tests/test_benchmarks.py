"""Tests for this project's own benchmark scripts and their README.

The scripts copied from Part 1 are tested in
tests/part1/ch08_hardware/test_hardware.py. The smoke runs need Numba
(uv run --group bench pytest tests/test_benchmarks.py)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from numprog.part1.ch08_hardware import hardware as hw

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script", "extra", "csv", "variants"),
    [
        ("bench_spmv.py", [], "spmv.csv", {"csr", "ell"}),
        (
            "bench_parallel.py",
            [],
            "parallel.csv",
            {"jacobi", "red_black", "gauss_seidel"},
        ),
        (
            "bench_parallel.py",
            ["--experiment", "scaling"],
            "parallel_scaling.csv",
            {"strong", "weak"},
        ),
    ],
)
def test_bench_quick_run_leaves_the_stored_data_alone(
    tmp_path, script, extra, csv, variants
) -> None:
    pytest.importorskip("numba")
    # a copy of the scripts takes tmp_path/repo for the repository
    repo, scratch = tmp_path / "repo", tmp_path / "scratch"
    scratch.mkdir()
    shutil.copytree(ROOT / "benchmarks", repo / "benchmarks")
    subprocess.run(
        [sys.executable, str(repo / "benchmarks" / script), "--quick", *extra],
        check=True,
        env={**os.environ, "TMPDIR": str(scratch)},
    )
    assert not list(repo.rglob("*.csv"))
    (written,) = scratch.rglob("*.csv")
    assert written.name == csv
    table = hw.read_results(written)
    assert set(table.variants()) == variants
    assert set(hw.REQUIRED_META) <= set(table.meta)


def test_bench_readme_names_the_machine_of_every_table() -> None:
    text = (ROOT / "benchmarks" / "README.md").read_text(encoding="utf-8")
    text = text.split("## Hardware of the stored results")[1]
    cloud = next(p for p in text.split("\n\n") if "cloud VM" in p)
    for path in sorted((ROOT / "src/numprog/data").glob("*.csv")):
        on_xeon = "Xeon" in hw.read_results(path).meta["cpu"]
        assert (f"`{path.name}`" in cloud) == on_xeon, path.name
