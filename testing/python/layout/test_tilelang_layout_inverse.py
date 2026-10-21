"""Tests for validating inverses of TileLang layouts."""

import pytest
from tvm import arith

from tilelang.layout import Layout


def test_inverse_accepts_bijective_split():
    layout = Layout([128], lambda i: [i // 8, i % 8])

    inverse = layout.inverse()

    assert [int(dim) for dim in inverse.get_input_shape()] == [16, 8]
    assert [int(dim) for dim in inverse.get_output_shape()] == [128]


def test_inverse_rejects_non_round_tripping_cyclic_shift():
    layout = Layout([128], lambda i: (i + 1) % 128)

    with pytest.raises(Exception, match="non-round-tripping inverse"):
        layout.inverse()


@pytest.mark.parametrize("stride,offset", [(1, 1), (2, 0), (2, 1), (3, 2)])
def test_inverse_accepts_injective_strided_layout(stride, offset):
    layout = Layout([4], lambda i: stride * i + offset)
    inverse = layout.inverse()
    analyzer = arith.Analyzer()
    for i in range(4):
        physical = layout.map_forward_index([i])
        recovered = inverse.map_forward_index(physical)
        assert int(analyzer.simplify(recovered[0])) == i


@pytest.mark.parametrize("pitch", [8, 9, 12, 17])
def test_inverse_accepts_padded_split_layout(pitch):
    layout = Layout([4, 256], lambda i, j: [i * pitch + j // 32, j % 32])
    inverse = layout.inverse()
    analyzer = arith.Analyzer()
    for i in range(4):
        for j in range(256):
            physical = layout.map_forward_index([i, j])
            recovered = inverse.map_forward_index(physical)
            assert [int(analyzer.simplify(value)) for value in recovered] == [i, j]


def test_inverse_rejects_overlapping_padded_rows():
    layout = Layout([4, 256], lambda i, j: [i * 7 + j // 32, j % 32])
    with pytest.raises(Exception, match="has errors|non-round-tripping inverse"):
        layout.inverse()


def test_inverse_proves_large_padded_layout_without_enumeration():
    layout = Layout([1024, 1024], lambda i, j: i * 1025 + j)
    inverse = layout.inverse()
    analyzer = arith.Analyzer()
    for i, j in [(0, 0), (0, 1023), (512, 511), (1023, 1023)]:
        recovered = inverse.map_forward_index([i * 1025 + j])
        assert [int(analyzer.simplify(value)) for value in recovered] == [i, j]


if __name__ == "__main__":
    pytest.main([__file__])
