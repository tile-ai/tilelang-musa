"""MP31 FP8 printing and real SQMMA pipeline visualization."""

from pathlib import Path

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.backend import create_backend_context
from tilelang.tools.pass_visualizer import build_module, capture_structure, inspect_structure, StructureTreePassInstrument
from tilelang.tools.pass_visualizer.viewer import build_pass_data, emit_html, emit_txt

from testing.musa.common.basic.test_common_debug import debug_print_buffer


def _small_module():
    from tilelang.tools.pass_visualizer.examples.gemm_relu import gemm_relu

    func = gemm_relu.get_tir(M=128, N=128, K=128, block_M=64, block_N=64, block_K=32)
    return build_module(func, target={"kind": "musa", "arch": "mp_31"})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_debug_print_buffer_fp8():
    debug_print_buffer(dtype=T.float8_e4m3fn)
    debug_print_buffer(dtype=T.float8_e5m2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_visualizer_records_real_pipeline_order():
    mod, target = _small_module()
    instrument = StructureTreePassInstrument()
    with tvm.transform.PassContext(opt_level=3, instruments=[instrument]), target:
        create_backend_context(target).lower(mod)
    names = [record.name for record in instrument.ordered_records()]
    assert names
    for expected in ("LayoutInference", "LowerTileOp", "LowerL2Persistent"):
        assert any(expected in name for name in names), names
    assert not any("LowerBlackwell2SM" in name for name in names)
    layout = next(index for index, name in enumerate(names) if "LayoutInference" in name)
    lower = next(index for index, name in enumerate(names) if "LowerTileOp" in name)
    l2 = next(index for index, name in enumerate(names) if "LowerL2Persistent" in name)
    assert layout < lower < l2
    assert any("FastDivmod" in name for name in names)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_visualizer_inspect_structure_expands_tile_fields(capsys):
    mod, _ = _small_module()
    inspect_structure(mod)
    output = capsys.readouterr().out
    for expected in ("PrimFunc", "SBlock", "T.gemm", "a_region"):
        assert expected in output


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_visualizer_capture_structure_returns_lines():
    mod, _ = _small_module()
    lines = capture_structure(mod)
    assert isinstance(lines, list) and lines
    assert any("PrimFunc" in line for line in lines)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_visualizer_dispatches_manifest_hook(monkeypatch):
    from types import SimpleNamespace
    from tilelang.tools.pass_visualizer import viewer
    from tilelang.tools.pass_visualizer.examples import gemm_relu

    @tvm.transform.module_pass(opt_level=0, name="test.MUSAInspection")
    def inspect(mod, _ctx):
        return mod

    def lower(mod, target):
        assert target.kind.name == "musa"
        return inspect(mod)

    def unexpected(*args):
        raise AssertionError("MUSA inspection must not use the CUDA prologue")

    monkeypatch.setattr(viewer, "create_backend_context", lambda target: SimpleNamespace(module=SimpleNamespace(visualization_lower=lower)))
    monkeypatch.setattr(viewer, "CUDAPassPipelineBodyPrologue", unexpected)
    path = Path(gemm_relu.__file__)
    _, stages = build_pass_data(str(path), None, "musa", dict(M=128, N=128, K=128, block_M=64, block_N=64, block_K=32), path.read_text())
    assert [stage["name"] for stage in stages] == ["source code", "(input)", "[01] MUSAInspection"]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_visualizer_build_pass_data_and_emit():
    from tilelang.tools.pass_visualizer.examples import gemm_relu

    path = Path(gemm_relu.__file__)
    kwargs = dict(M=128, N=128, K=128, block_M=64, block_N=64, block_K=32)
    name, stages = build_pass_data(str(path), None, "musa", kwargs, path.read_text())
    assert name == "gemm_relu"
    assert len(stages) >= 3
    assert all({"name", "flag", "rows"} <= stage.keys() for stage in stages)
    assert {"source", "input"} <= {stage["flag"] for stage in stages}
    html = emit_html(name, stages)
    for expected in ("Pass browser", "gemm_relu", "FastDivmod"):
        assert expected in html
    assert "LowerBlackwell2SM" not in html
    text = emit_txt(name, stages)
    assert "kernel: gemm_relu" in text and "T.gemm" in text
    assert "sqmma" in text
