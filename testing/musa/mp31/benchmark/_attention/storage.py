"""Frozen MP31 model dependency adapted to current MUSA interfaces."""


def _row_major_strides(shape):
    stride = 1
    strides = []
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    return tuple(reversed(strides))


def cosize(shape, strides=None):
    shape = tuple(shape)
    if strides is None:
        strides = _row_major_strides(shape)
    else:
        strides = tuple(strides)
        assert len(shape) == len(strides), "shape and strides must have the same rank"
    size = 1
    for extent, stride in zip(shape, strides):
        size += (extent - 1) * stride
    return size
