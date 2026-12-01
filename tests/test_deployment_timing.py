import ast
import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def benchmark_namespace():
    notebookPath = Path(__file__).resolve().parents[1] / "deliverable_3.ipynb"
    notebook = json.loads(notebookPath.read_text(encoding="utf-8"))
    source = next(cell["source"] for cell in notebook["cells"]
                  if cell["id"] == "full-pipeline-timing")
    tree = ast.parse("".join(source))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {"pd": pd}
    exec(compile(tree, str(notebookPath), "exec"), namespace)
    return namespace


def test_full_frame_benchmark_discards_warmup_and_uses_wall_time(benchmark_namespace):
    calls = []

    def time_frame(path):
        calls.append(path)
        run = len(calls)
        records = [
            {"stage": "load_flat", "seconds": float(run), "success": True},
            {"stage": "demosaic", "seconds": 2.0 * run, "success": True},
        ]
        return 10.0 * run, records, (120, 160)

    benchmark_namespace["time_classical_frame"] = time_frame
    result = benchmark_namespace["benchmark_classical_pipeline"]("frame.dng", 2)
    assert len(calls) == 3
    assert result["frame_shape"] == (120, 160)
    assert result["wall_ms"] == pytest.approx([25000, 7071.067811865475])
    assert result["slowest_stage"] == "demosaic"
    assert result["slowest_fraction"] == pytest.approx([0.2, 0])
    assert result["stage_summary"].loc["demosaic", "mean_ms"] == 5000


def test_full_frame_benchmark_rejects_bad_runs(benchmark_namespace):
    benchmark = benchmark_namespace["benchmark_classical_pipeline"]
    with pytest.raises(ValueError, match="at least two"):
        benchmark("frame.dng", 1)

    records = [{"stage": "demosaic", "seconds": 1.0, "success": False}]
    benchmark_namespace["time_classical_frame"] = lambda path: (2.0, records, (10, 10))
    with pytest.raises(ValueError, match="did not complete"):
        benchmark("frame.dng", 2)


@pytest.mark.parametrize("stages", [
    [["demosaic"], ["demosaic", "demosaic"]],
    [["demosaic"], ["denoise"]],
])
def test_full_frame_benchmark_rejects_inconsistent_stages(benchmark_namespace, stages):
    stageRuns = iter([stages[0], *stages])

    def time_frame(path):
        records = [{"stage": stage, "seconds": 1.0, "success": True}
                   for stage in next(stageRuns)]
        return 2.0, records, (10, 10)

    benchmark_namespace["time_classical_frame"] = time_frame
    with pytest.raises(ValueError, match="stage"):
        benchmark_namespace["benchmark_classical_pipeline"]("frame.dng", 2)
