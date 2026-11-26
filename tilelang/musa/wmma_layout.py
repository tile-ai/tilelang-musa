"""MUSA WMMA operand permutations and their accumulator layout."""

from collections.abc import Callable

from tilelang import tvm
from tilelang.layout import Fragment
from tilelang.musa.target import target_is_musa
from tilelang.tileop.base import GemmWarpPolicy
from tilelang.utils.language import is_fragment, is_full_region
from tvm import arith, tirx
from tvm.ir import Range
from tvm.target import Target


def _prove_permutation(expression, variable, extent, analyzer, role):
    if not analyzer.can_prove(expression >= 0) or not analyzer.can_prove(expression < extent):
        raise ValueError(f"WMMA {role} permutation must stay inside its spatial axis")
    try:
        mapping = tirx.IndexMap([variable], [expression], None)
        inverse = mapping.inverse([Range(0, extent)])
        if not analyzer.can_prove_equal(inverse.map_indices([expression])[0], variable):
            raise ValueError("non-bijective permutation")
    except (tvm.error.TVMError, ValueError) as error:
        raise ValueError(f"WMMA {role} permutation must be a provable bijection") from error


def _compose_layout(native, axis, permutation):
    def forward(i, j, rep=None):
        coordinates = [i, j]
        coordinates[axis] = permutation(coordinates[axis])
        if rep is not None:
            coordinates.insert(0, rep.var)
        return native.map_forward_thread(coordinates)[0], native.map_forward_index(coordinates)[0]

    return Fragment(list(native.get_input_shape()), forward, replicate=int(native.replicate_size))


def _make_operand_layout(role, block_m, block_n, block_k, threads, dtype, accum_dtype, transpose_A, transpose_B, policy, permutation):
    # Reuse the actual GEMM selector and native SDK layout inference.
    from tilelang import language as T

    target = Target.current(allow_none=False)
    if not target_is_musa(target):
        raise ValueError("WMMA permutation layouts require a MUSA target")
    a = tirx.decl_buffer((block_k, block_m) if transpose_A else (block_m, block_k), dtype, scope="local.fragment")
    b = tirx.decl_buffer((block_n, block_k) if transpose_B else (block_k, block_n), dtype, scope="local.fragment")
    c = tirx.decl_buffer((block_m, block_n), accum_dtype, scope="local.fragment")
    call = T.gemm(a, b, c, transpose_A=transpose_A, transpose_B=transpose_B, policy=policy)
    gemm = call.op.get_attr("TLOpBuilder")(call.args, call.annotations)
    instruction = gemm._select_gemm_instruction(int(threads), target)
    if instruction != "musa.wmma":
        raise ValueError("WMMA permutation layouts require a native MUSA matrix instruction")
    impl = gemm._get_implementation_class(instruction, target)(gemm)
    layouts = impl.infer_layout(target, int(threads))
    buffer = a if role == "A" else b
    native = layouts[buffer]
    if permutation is None:
        return native
    if not callable(permutation):
        raise TypeError(f"WMMA {role} permutation must be callable or None")
    axis = (1 if transpose_A else 0) if role == "A" else (0 if transpose_B else 1)
    variable = tirx.Var("permutation_axis", "int32")
    extent = int(block_m if role == "A" else block_n)
    analyzer = arith.Analyzer()
    analyzer.bind(variable, Range(0, extent))
    expression = analyzer.simplify(permutation(variable))
    _prove_permutation(expression, variable, extent, analyzer, role)
    # The shared verifier also enforces the supported dtype/scope contract,
    # spatial-only mapping and native thread/register bounds.
    actual = _compose_layout(native, axis, permutation)
    if actual.is_equal(native):
        return native
    _validate_permuted_operands(impl)
    _operand_permutation(impl, role, actual, native)
    return actual


def make_wmma_a_permutation_layout(
    block_m: int,
    block_n: int,
    block_k: int,
    *,
    threads: int = 128,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    m_permutation: Callable | None = None,
) -> Fragment:
    """Build native WMMA A layout, optionally permuting its logical M rows.

    Dimensions, threads, types, transpose flags and policy must match T.gemm.
    m_permutation maps a logical row to a row slot of the native A layout.
    None and the identity function both return the native layout. Nonidentity
    permutations require full FP16/BF16 register A/B and FP32 C tiles, preserve
    K and replicated warp ownership, and must be provable bounded bijections.
    Construct inside the active MUSA target context, for example in a JIT
    factory. Annotate only A to infer the corresponding row permutation of C.
    """
    return _make_operand_layout(
        "A", block_m, block_n, block_k, threads, dtype, accum_dtype, transpose_A, transpose_B, policy, m_permutation
    )


def make_wmma_b_permutation_layout(
    block_m: int,
    block_n: int,
    block_k: int,
    *,
    threads: int = 128,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    n_permutation: Callable | None = None,
) -> Fragment:
    """Build native WMMA B layout, optionally permuting its logical N columns.

    Parameters follow make_wmma_a_permutation_layout, except n_permutation
    maps logical N columns to native B column slots. Both operands may be
    annotated together; GEMM composes their row/column permutations into C.
    This declaration does not change logical matrix values or move C data.
    """
    return _make_operand_layout(
        "B", block_m, block_n, block_k, threads, dtype, accum_dtype, transpose_A, transpose_B, policy, n_permutation
    )


def _validate_permuted_operands(gemm):
    if (
        not gemm.is_gemm_rr()
        or getattr(gemm, "has_mxscale", False)
        or "musa_blockscaled_gran_a" in gemm.gemm_node.annotations
        or str(gemm.A.dtype) not in ("float16", "bfloat16")
        or gemm.A.dtype != gemm.B.dtype
        or str(gemm.C.dtype) != "float32"
        or any(not is_full_region(region) for region in (gemm.ARegion, gemm.BRegion, gemm.CRegion))
    ):
        raise ValueError("WMMA A/B permutations require complete unscaled FP16/BF16 register operands and FP32 C")


def _operand_permutation(gemm, role, actual, native):
    analyzer = arith.Analyzer()
    variables = [tirx.Var(f"{role.lower()}_axis{i}", "int32") for i in range(2)]
    for variable, extent in zip(variables, native.get_input_shape()):
        analyzer.bind(variable, Range(0, extent))
    replicated = len(native.get_forward_vars()) == 3
    if len(actual.get_forward_vars()) != len(native.get_forward_vars()) or not analyzer.can_prove_equal(
        actual.replicate_size, native.replicate_size
    ):
        raise ValueError(f"WMMA {role} layout must preserve replicated thread ownership")
    inverse = native.inverse()
    rep = tirx.Var(f"{role.lower()}_rep", "int32")
    if replicated:
        analyzer.bind(rep, Range(0, inverse.get_output_shape()[2]))
    coordinates = ([rep] if replicated else []) + variables
    register = actual.map_forward_index(coordinates)
    if len(register) != 1:
        raise ValueError(f"WMMA {role} requires a single register index")
    thread = actual.map_forward_thread(coordinates)[0]
    mapped = [analyzer.simplify(value) for value in inverse.map_forward_index([register[0], thread])]
    axis = (1 if gemm.trans_A else 0) if role == "A" else (0 if gemm.trans_B else 1)
    spatial, reduction = variables[axis], variables[1 - axis]
    if not analyzer.can_prove_equal(mapped[1 - axis], reduction) or (replicated and not analyzer.can_prove_equal(mapped[2], rep)):
        raise ValueError(f"WMMA {role} layout may only permute its spatial axis; K and replicated warp ownership must be unchanged")
    permutation = analyzer.simplify(
        tirx.stmt_functor.substitute(mapped[axis], {reduction: tirx.IntImm("int32", 0), rep: tirx.IntImm("int32", 0)})
    )
    if not analyzer.can_prove_equal(mapped[axis], permutation):
        raise ValueError(f"WMMA {role} permutation must be independent of K and replication")
    _prove_permutation(permutation, spatial, int(gemm.M if role == "A" else gemm.N), analyzer, role)
    canonical = list(variables)
    canonical[axis] = permutation
    canonical = ([rep] if replicated else []) + canonical
    if not analyzer.can_prove_equal(native.map_forward_index(canonical)[0], register[0]) or not analyzer.can_prove_equal(
        native.map_forward_thread(canonical)[0], thread
    ):
        raise ValueError(f"WMMA {role} layout does not preserve native register/thread bounds")
    return spatial, permutation


def infer_wmma_permutation_layouts(gemm, layouts):
    declared = gemm.gemm_node.annotations.get("musa_wmma_operand_layouts", {})
    permutations = {}
    for role, buffer in (("A", gemm.A), ("B", gemm.B)):
        if role not in declared or not is_fragment(buffer):
            continue
        actual, native = declared[role], layouts[buffer]
        if not isinstance(actual, Fragment) or not tvm.ir.structural_equal(actual.get_input_shape(), native.get_input_shape()):
            raise ValueError(f"WMMA {role} layout requires the complete native operand shape")
        if actual.is_equal(native):
            continue
        _validate_permuted_operands(gemm)
        permutations[role] = _operand_permutation(gemm, role, actual, native)
        layouts[buffer] = actual
    if not permutations:
        return
    native_c = layouts[gemm.C]

    def forward(m, n):
        coordinates = [m, n]
        for axis, role in enumerate(("A", "B")):
            if role in permutations:
                variable, permutation = permutations[role]
                coordinates[axis] = tirx.stmt_functor.substitute(permutation, {variable: coordinates[axis]})
        return native_c.map_forward_thread(coordinates)[0], native_c.map_forward_index(coordinates)[0]

    layouts[gemm.C] = Fragment(list(native_c.get_input_shape()), forward)


def validate_wmma_permutation_layouts(gemm, layout_map, target, thread_bounds):
    if "musa_wmma_operand_layouts" not in gemm.gemm_node.annotations:
        return
    if int(thread_bounds.min) != 0:
        raise ValueError("Declared WMMA operand layouts require a zero-based thread range")
    for buffer, expected in gemm.infer_layout(target, int(thread_bounds.extent)).items():
        if is_fragment(buffer) and (
            buffer not in layout_map
            or not tvm.ir.structural_equal(expected.get_input_shape(), layout_map[buffer].get_input_shape())
            or not expected.is_equal(layout_map[buffer])
        ):
            raise ValueError("Declared WMMA layout does not match the actual GEMM fragment ABI")
