"""Python launcher for MTRTC, using the same lowered ABI as MUSA Cython."""

import math

from tvm import tirx

from tilelang.musa.adapter.wrapper import MUSAWrapper, _HostLauncher


class MTRTCWrapper(MUSAWrapper):
    def wrap(self, source):
        if self.host_mod is None or self.device_mod is None:
            raise ValueError("MTRTC requires lowered host and device modules")
        return _PythonHostLauncher(self).generate(source)


class _PythonHostLauncher(_HostLauncher):
    def __init__(self, wrapper):
        super().__init__(wrapper)
        self.pointer_names = {self.arguments_by_name[b.data.name] for b in self.primary.buffer_map.values()}
        self.descriptor_names = set()

    def expr(self, node):
        if isinstance(node, tirx.Var):
            name = self.name(node)
            return f"_address({name})" if name in self.pointer_names else name
        if isinstance(node, tirx.StringImm):
            return repr(node.value)
        if isinstance(node, tirx.IntImm):
            return repr(node.value)
        if isinstance(node, tirx.FloatImm):
            value = float(node.value)
            if math.isnan(value):
                return "float('nan')"
            if math.isinf(value):
                return "float('-inf')" if value < 0 else "float('inf')"
            return repr(value)
        if isinstance(node, tirx.Cast):
            dtype = str(node.dtype)
            inner = self.expr(node.value)
            if dtype in ("float16", "bfloat16"):
                return f"float({inner})"
            if dtype == "bool":
                return f"bool({inner})"
            ctype = self.parameter_type(node)
            if dtype == "handle":
                return f"({ctype}({inner}).value or 0)"
            if dtype.startswith(("int", "uint")):
                inner = f"int({inner})"
            return f"{ctype}({inner}).value"
        if isinstance(node, tirx.Select):
            return f"({self.expr(node.true_value)} if {self.expr(node.condition)} else {self.expr(node.false_value)})"
        if isinstance(node, tirx.Not):
            return f"(not {self.expr(node.a)})"
        if isinstance(node, tirx.Div) and str(node.dtype).startswith(("int", "uint")):
            return f"_truncdiv({self.expr(node.a)}, {self.expr(node.b)})"
        if isinstance(node, tirx.Mod) and str(node.dtype).startswith(("int", "uint")):
            return f"_truncmod({self.expr(node.a)}, {self.expr(node.b)})"
        for cls, operator in (
            (tirx.Add, "+"), (tirx.Sub, "-"), (tirx.Mul, "*"),
            (tirx.Div, "/"), (tirx.Mod, "%"), (tirx.FloorDiv, "//"), (tirx.FloorMod, "%"),
            (tirx.EQ, "=="), (tirx.NE, "!="), (tirx.LT, "<"), (tirx.LE, "<="),
            (tirx.GT, ">"), (tirx.GE, ">="), (tirx.And, "and"), (tirx.Or, "or"),
        ):
            if isinstance(node, cls):
                return f"({self.expr(node.a)} {operator} {self.expr(node.b)})"
        for cls, function in ((tirx.Min, "min"), (tirx.Max, "max")):
            if isinstance(node, cls):
                return f"{function}({self.expr(node.a)}, {self.expr(node.b)})"
        if isinstance(node, tirx.Call):
            op, args = node.op.name, node.args
            if op == "tirx.if_then_else":
                return f"({self.expr(args[1])} if {self.expr(args[0])} else {self.expr(args[2])})"
            if op == "tirx.handle_add_byte_offset":
                return f"({self.expr(args[0])} + {self.expr(args[1])})"
            for name, operator in (("shift_left", "<<"), ("shift_right", ">>"), ("bitwise_and", "&"), ("bitwise_or", "|"), ("bitwise_xor", "^")):
                if op == "tirx." + name:
                    return f"({self.expr(args[0])} {operator} {self.expr(args[1])})"
            if op == "tirx.bitwise_not":
                return f"(~{self.expr(args[0])})"
            if op == "tirx.call_pure_extern" and args[0].value == "__builtin_clz":
                return f"(32 - int({self.expr(args[1])}).bit_length())"
        raise ValueError(f"Unsupported MTRTC host expression: {node}")

    @staticmethod
    def parameter_type(param):
        dtype = str(param.dtype)
        if dtype == "handle":
            return "ctypes.c_void_p"
        if dtype == "float16":
            return "Float16Scalar"
        if dtype == "float32":
            return "ctypes.c_float"
        if dtype == "float64":
            return "ctypes.c_double"
        if dtype == "bool":
            return "ctypes.c_bool"
        if dtype in {f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)}:
            return "ctypes.c_" + dtype
        raise NotImplementedError(f"Unsupported MTRTC scalar parameter: {dtype}")

    def packed(self, call):
        name = call.args[0].value
        args = list(call.args[1:])
        if name in self.kernels:
            func = self.kernels[name]
            count = len(func.params)
            launch = {f"{kind}.{axis}": "1" for kind in ("blockIdx", "threadIdx") for axis in "xyz"}
            launch["tirx.use_dyn_shared_memory"] = "0"
            position = count
            for tag in func.attrs.get("tirx.kernel_launch_params", []):
                tag = str(tag)
                if tag not in launch:
                    raise NotImplementedError(f"Unsupported MTRTC launch attribute: {tag}")
                launch[tag] = self.expr(args[position])
                position += 1
            if position != len(args):
                raise ValueError(f"MTRTC argument count mismatch for {name}")
            dims = ["(" + ", ".join(launch[f"{kind}.{axis}"] for axis in "xyz") + ")" for kind in ("blockIdx", "threadIdx")]
            values, types = [], []
            for param, arg in zip(func.params, args[:count]):
                expression = self.expr(arg)
                if expression in self.descriptor_names:
                    values.append(expression + ".address")
                    types.append("DIRECT_ADDRESS")
                else:
                    values.append(expression)
                    types.append(self.parameter_type(param))
            self.emit(f"launch_kernel(kernels[{name!r}], {dims[0]}, {dims[1]}, {launch['tirx.use_dyn_shared_memory']}, [{', '.join(values)}], [{', '.join(types)}], stream)")
        elif name == "__tvm_musa_tensordesc_create_tiled":
            rank = int(args[2])
            if not 1 <= rank <= 5 or len(args) != rank * 4 + 8:
                raise ValueError("Invalid MP31 TME descriptor metadata")
            dims = ", ".join(self.expr(v) for v in args[4:4 + rank])
            strides = ", ".join(self.expr(v) for v in args[5 + rank:4 + 2 * rank])
            self.emit(f"encode_tensor_descriptor({self.expr(args[0])}, {self.expr(args[1])}, {rank}, {self.expr(args[3])}, [{dims}], [{strides}], {self.expr(args[4 + 4 * rank])}, {self.expr(args[-1])})")
        elif name == "__tvm_musa_l2_scope_begin":
            state = self.expr(args[0])
            self.emit(f"{state} = begin_l2_persistent()")
            self.emit(f"_l2_scopes.append({state})")
        elif name == "__tvm_musa_l2_set_window":
            self.emit(f"set_l2_persistent_window(stream, {', '.join(self.expr(v) for v in args)})")
        elif name == "__tvm_musa_l2_scope_end":
            state = self.expr(args[0])
            self.emit(f"end_l2_persistent(stream, {state})")
            self.emit(f"_l2_scopes.remove({state})")
        else:
            raise NotImplementedError(f"Unsupported MTRTC host call: {name}")

    def fail_unless(self, condition, message):
        self.emit(f"if not ({condition}):")
        self.indent += 1
        self.emit(f"raise ValueError({message!r})")
        self.indent -= 1

    def stmt(self, node):
        if isinstance(node, tirx.Bind):
            name = self.name(node.var, declare=True)
            value = node.value
            if isinstance(value, tirx.Call) and value.op.name == "tirx.tvm_stack_alloca":
                if node.var in self.descriptors:
                    self.descriptor_names.add(name)
                    self.emit(f"{name} = MUTensorDescriptor()")
                elif node.var in self.robust or node.var in self.im2col_params:
                    raise NotImplementedError("MTRTC host robust/im2col parameters are not supported; use tvm_ffi or cython")
                elif value.args[0].value == "tvm_ffi_any":
                    self.emit(f"{name} = None")
                else:
                    raise NotImplementedError(f"Unsupported MTRTC stack allocation: {value}")
            else:
                self.emit(f"{name} = {self.expr(value)}")
        elif isinstance(node, tirx.IfThenElse):
            self.emit(f"if {self.expr(node.condition)}:")
            self.indent += 1
            self.stmt(node.then_case)
            self.indent -= 1
            if node.else_case is not None:
                self.emit("else:")
                self.indent += 1
                self.stmt(node.else_case)
                self.indent -= 1
        elif isinstance(node, tirx.For):
            if node.step is not None and not (isinstance(node.step, tirx.IntImm) and int(node.step) == 1):
                raise NotImplementedError("MTRTC host loops require unit steps")
            name = self.name(node.loop_var, declare=True)
            self.emit(f"for {name} in range({self.expr(node.min)}, {self.expr(node.min)} + {self.expr(node.extent)}):")
            self.indent += 1
            self.stmt(node.body)
            self.indent -= 1
        else:
            super().stmt(node)

    def generate(self, source):
        if "#include <tl_templates/musa/common/distributed.h>" in source:
            raise NotImplementedError("MTRTC distributed metadata initialization is not supported; use tvm_ffi or cython")
        scopes = []
        def visit(node):
            if isinstance(node, tirx.AttrStmt) and node.attr_key == "compute_scope":
                scopes.append(node.body)
        tirx.stmt_functor.post_order_visit(self.host.body, visit)
        if len(scopes) != 1:
            raise ValueError("MTRTC requires one lowered host compute scope")
        self.indent = 2
        self.stmt(scopes[0])
        body = "\n".join(self.lines) or "    pass"
        header = '''# Generated by TileLang MUSA runtime compiler.
import ctypes
from tilelang.musa.adapter.mtrtc.driver import (
    DIRECT_ADDRESS, Float16Scalar, MUTensorDescriptor,
    launch_kernel, encode_tensor_descriptor,
    begin_l2_persistent, set_l2_persistent_window, end_l2_persistent,
)

def _address(value):
    return value.data_ptr() if hasattr(value, "data_ptr") else int(value)

def _truncdiv(a, b):
    quotient = abs(a) // abs(b)
    return -quotient if (a < 0) != (b < 0) else quotient

def _truncmod(a, b):
    return a - _truncdiv(a, b) * b

'''
        arguments = ["kernels", *[name for _, name in self.arguments]]
        host = header + f"_function_names = {list(self.kernels)!r}\n\ndef call({', '.join(arguments)}, stream=0):\n  _l2_scopes = []\n  try:\n{body}\n  finally:\n    for state in reversed(_l2_scopes):\n      end_l2_persistent(stream, state)\n"
        return {"host_func": host, "function_names": list(self.kernels)}
