"""Generate a MUSA Cython launcher from compiler-lowered host/device IR."""

import json
import re

from tvm import tirx

from tilelang.utils.language import retrieve_func_from_module


def _ctype(dtype):
    name = str(dtype)
    if name == "handle":
        return "void*"
    if name == "bool":
        return "bool"
    if name in ("float16", "bfloat16", "float32"):
        return "float"
    if name == "float64":
        return "double"
    if re.fullmatch(r"u?int(8|16|32|64)", name):
        return name + "_t"
    raise ValueError(f"Unsupported MUSA host scalar dtype: {dtype}")


class MUSAWrapper:
    def __init__(self, target, dynamic_symbolic_map):
        self.target = target
        self.dynamic_symbolic_map = dynamic_symbolic_map
        self.pass_configs = None
        self.host_mod = self.device_mod = None

    def assign_optimized_module(self, mod):
        self.mod = mod

    def assign_pass_configs(self, configs):
        self.pass_configs = configs

    def assign_host_module(self, mod):
        self.host_mod = mod

    def assign_device_module(self, mod):
        self.device_mod = mod

    def wrap(self, source):
        if self.host_mod is None or self.device_mod is None:
            raise ValueError("MUSA Cython requires pre-lowered host_mod and device_mod")
        return _HostLauncher(self).generate(source)


class _HostLauncher:
    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.primary = retrieve_func_from_module(wrapper.mod)
        self.host = retrieve_func_from_module(wrapper.host_mod)
        self.kernels = {var.name_hint: func for var, func in wrapper.device_mod.functions.items()}
        self.names = {}
        self.arguments_by_name = {}
        self.arguments = []
        self.lines = []
        self.indent = 1
        self.serial = 0
        for param in self.primary.params:
            buffer = self.primary.buffer_map.get(param)
            variable = buffer.data if buffer is not None else param
            name = "arg_" + str(len(self.arguments))
            self.arguments.append(("void*" if buffer is not None else _ctype(param.dtype), name))
            self.arguments_by_name[variable.name] = name
            self.names[variable] = name
        for var in wrapper.dynamic_symbolic_map:
            if var.name not in self.arguments_by_name:
                name = "arg_" + str(len(self.arguments))
                # The common Cython call ABI appends inferred symbols as int64.
                self.arguments.append(("int64_t", name))
                self.arguments_by_name[var.name] = name
                self.names[var] = name
        self.descriptors = self.host.attrs.get("tma_descriptor_args", {})
        self.robust = self.host.attrs.get("robust_descriptor_args", {})
        self.im2col_params = self.host.attrs.get("musa_im2col_parameter_args", {})

    def name(self, var, declare=False):
        if declare:
            name = "host_" + str(self.serial)
            self.serial += 1
            self.names[var] = name
        elif var not in self.names:
            if var.name not in self.arguments_by_name:
                raise ValueError(f"Unbound MUSA launcher variable: {var}")
            self.names[var] = self.arguments_by_name[var.name]
        return self.names[var]

    def expr(self, node):
        if isinstance(node, tirx.Var):
            return self.name(node)
        if isinstance(node, tirx.StringImm):
            return json.dumps(node.value)
        if isinstance(node, (tirx.IntImm, tirx.FloatImm)):
            return f"static_cast<{_ctype(node.dtype)}>({node.value!r})"
        if isinstance(node, tirx.Cast):
            return f"static_cast<{_ctype(node.dtype)}>({self.expr(node.value)})"
        if isinstance(node, tirx.Select):
            return f"({self.expr(node.condition)} ? {self.expr(node.true_value)} : {self.expr(node.false_value)})"
        if isinstance(node, tirx.Not):
            return f"(!{self.expr(node.a)})"
        for cls, operator in (
            (tirx.Add, "+"),
            (tirx.Sub, "-"),
            (tirx.Mul, "*"),
            (tirx.Div, "/"),
            (tirx.Mod, "%"),
            (tirx.EQ, "=="),
            (tirx.NE, "!="),
            (tirx.LT, "<"),
            (tirx.LE, "<="),
            (tirx.GT, ">"),
            (tirx.GE, ">="),
            (tirx.And, "&&"),
            (tirx.Or, "||"),
        ):
            if isinstance(node, cls):
                return f"({self.expr(node.a)} {operator} {self.expr(node.b)})"
        for cls, function in (
            (tirx.Min, "std::min"),
            (tirx.Max, "std::max"),
            (tirx.FloorDiv, "tl::cython::floor_div"),
            (tirx.FloorMod, "tl::cython::floor_mod"),
        ):
            if isinstance(node, cls):
                return f"{function}({self.expr(node.a)}, {self.expr(node.b)})"
        if isinstance(node, tirx.Call):
            op = node.op.name
            args = node.args
            if op == "tirx.if_then_else":
                return f"({self.expr(args[0])} ? {self.expr(args[1])} : {self.expr(args[2])})"
            if op == "tirx.handle_add_byte_offset":
                return f"(static_cast<char*>({self.expr(args[0])}) + {self.expr(args[1])})"
            for name, operator in (
                ("shift_left", "<<"),
                ("shift_right", ">>"),
                ("bitwise_and", "&"),
                ("bitwise_or", "|"),
                ("bitwise_xor", "^"),
            ):
                if op == "tirx." + name:
                    return f"({self.expr(args[0])} {operator} {self.expr(args[1])})"
            if op == "tirx.bitwise_not":
                return f"(~{self.expr(args[0])})"
            if op == "tirx.call_pure_extern" and args[0].value == "__builtin_clz":
                return f"__builtin_clz({self.expr(args[1])})"
        raise ValueError(f"Unsupported expression in MUSA launcher: {node}")

    def emit(self, line):
        self.lines.append("  " * self.indent + line)

    def check(self, expression):
        self.emit(f"if ({expression}) return -1;")

    def fail_unless(self, condition, message):
        self.emit(
            f'if (!({condition})) {{ std::snprintf(tl::cython::error, sizeof(tl::cython::error), "%s", {json.dumps(message)}); return -1; }}'
        )

    def packed(self, call):
        name = call.args[0].value
        args = list(call.args[1:])
        if name in self.kernels:
            func = self.kernels[name]
            count = len(func.params)
            launch = {f"{kind}.{axis}": "1" for kind in ("blockIdx", "threadIdx") for axis in "xyz"}
            launch["tirx.use_dyn_shared_memory"] = "0"
            cooperative = False
            position = count
            for tag in func.attrs.get("tirx.kernel_launch_params", []):
                tag = str(tag)
                if tag == "tirx.use_cooperative_launch":
                    cooperative = True
                elif tag in launch:
                    launch[tag] = self.expr(args[position])
                    position += 1
                else:
                    raise ValueError(f"Unsupported MP31 launch attribute: {tag}")
            if position != len(args):
                raise ValueError(f"MUSA launcher argument count mismatch for {name}")
            dims = ["dim3(" + ", ".join(launch[f"{kind}.{axis}"] for axis in "xyz") + ")" for kind in ("blockIdx", "threadIdx")]
            values = [name, *dims, launch["tirx.use_dyn_shared_memory"], "stream", str(cooperative).lower()]
            values.extend(self.expr(arg) for arg in args[:count])
            self.check("tl::cython::launch(" + ", ".join(values) + ")")
        elif name == "__tvm_musa_tensordesc_create_tiled":
            rank = int(args[2])
            if not 1 <= rank <= 5 or len(args) != rank * 4 + 8:
                raise ValueError("Invalid MP31 TME descriptor metadata")
            desc = self.expr(args[0])
            dims = ", ".join(f"static_cast<uint64_t>({self.expr(x)})" for x in args[4 : 4 + rank])
            strides = ", ".join(f"static_cast<uint64_t>({self.expr(x)})" for x in args[4 + rank : 4 + 2 * rank])
            self.emit(f"uint64_t {desc}_dims[] = {{{dims}}};")
            self.emit(f"uint64_t {desc}_strides[] = {{{strides}}};")
            self.check(
                f"tl::cython::descriptor({desc}, {self.expr(args[1])}, {rank}, {self.expr(args[3])}, {desc}_dims, {desc}_strides, {self.expr(args[-1])})"
            )
        elif name == "__tvm_musa_im2col_parameter_create":
            if len(args) not in (3, 4):
                raise ValueError("Invalid MP31 im2col parameter metadata")
            values = []
            for value in args[1:]:
                expression = self.expr(value)
                self.fail_unless(f"({expression}) >= INT32_MIN && ({expression}) <= INT32_MAX", "MP31 im2col parameters must fit in int32")
                values.append(f"static_cast<int32_t>({expression})")
            self.emit(f"{self.expr(args[0])} = {{{', '.join(values)}}};")
        elif name == "__tvm_musa_robust_descriptor_create":
            size = self.expr(args[2])
            self.fail_unless(
                f"({size}) >= 0 && static_cast<uint64_t>({size}) <= UINT32_MAX", "Robust descriptor size_bytes must be in [0, 2**32-1]"
            )
            self.emit(f"{self.expr(args[0])} = tl::make_robust_desc({self.expr(args[1])}, {size});")
        elif name == "__tvm_musa_l2_scope_begin":
            self.check(f"tl::cython::l2_begin({self.expr(args[0])})")
        elif name == "__tvm_musa_l2_set_window":
            self.check(f"tl::cython::l2_window({', '.join(self.expr(x) for x in args)}, stream)")
        elif name == "__tvm_musa_l2_scope_end":
            self.check(f"tl::cython::l2_end({self.expr(args[0])}, stream)")
        else:
            raise ValueError(f"Unsupported host call in MUSA Cython launcher: {name}")

    def stmt(self, node):
        if isinstance(node, tirx.SeqStmt):
            for statement in node.seq:
                self.stmt(statement)
        elif isinstance(node, tirx.AttrStmt):
            self.stmt(node.body)
        elif isinstance(node, tirx.Bind):
            name = self.name(node.var, declare=True)
            value = node.value
            if isinstance(value, tirx.Call) and value.op.name == "tirx.tvm_stack_alloca":
                if node.var in self.descriptors:
                    self.emit(f"MUtensorDescriptor {name}{{}};")
                elif node.var in self.im2col_params:
                    lanes = len(self.im2col_params[node.var]) - 2
                    self.emit(f"__musa::i{lanes} {name}{{}};")
                elif node.var in self.robust:
                    self.emit(f"tl::robust_desc_t {name}{{}};")
                elif value.args[0].value == "tvm_ffi_any":
                    self.emit(f"uint64_t {name}[{int(value.args[1]) * 2}]{{}};")
                else:
                    raise ValueError(f"Unsupported MUSA host stack allocation: {value}")
            else:
                self.emit(f"{_ctype(node.var.dtype)} {name} = {self.expr(value)};")
        elif isinstance(node, tirx.AssertStmt):
            message = " ".join(part.value if isinstance(part, tirx.StringImm) else str(part) for part in node.message_parts)
            self.fail_unless(self.expr(node.condition), message)
        elif isinstance(node, tirx.Evaluate):
            if isinstance(node.value, tirx.Call) and node.value.op.name == "tirx.tvm_call_packed":
                self.packed(node.value)
            elif not isinstance(node.value, tirx.IntImm):
                raise ValueError(f"Unsupported MUSA host evaluation: {node}")
        elif isinstance(node, tirx.IfThenElse):
            self.emit(f"if ({self.expr(node.condition)}) {{")
            self.indent += 1
            self.stmt(node.then_case)
            self.indent -= 1
            if node.else_case is not None:
                self.emit("} else {")
                self.indent += 1
                self.stmt(node.else_case)
                self.indent -= 1
            self.emit("}")
        elif isinstance(node, tirx.For):
            if node.step is not None and not (isinstance(node.step, tirx.IntImm) and int(node.step) == 1):
                raise ValueError("MUSA Cython host loops require unit steps")
            name = self.name(node.loop_var, declare=True)
            self.emit(
                f"for ({_ctype(node.loop_var.dtype)} {name} = {self.expr(node.min)}; {name} < ({self.expr(node.min)} + {self.expr(node.extent)}); ++{name}) {{"
            )
            self.indent += 1
            self.stmt(node.body)
            self.indent -= 1
            self.emit("}")
        else:
            raise ValueError(f"Unsupported statement in MUSA launcher: {node}")

    def generate(self, source):
        scopes = []

        def visit(node):
            if isinstance(node, tirx.AttrStmt) and node.attr_key == "compute_scope":
                scopes.append(node.body)

        tirx.stmt_functor.post_order_visit(self.host.body, visit)
        if len(scopes) != 1:
            raise ValueError("MUSA Cython requires one lowered host compute scope")
        self.stmt(scopes[0])
        arguments = [f"{dtype} {name}" for dtype, name in self.arguments]
        arguments.append("musaStream_t stream")
        initialize = []
        if "#include <tl_templates/musa/common/distributed.h>" in source:
            initialize = [
                'extern "C" int init_table(const void* table, size_t count, musaStream_t stream) {',
                "  tl::cython::error[0] = 0;",
                '  if (!table || count < 3 || count > 1024) { std::snprintf(tl::cython::error, sizeof(tl::cython::error), "%s", "invalid distributed metadata table"); return -1; }',
                '  return tl::cython::runtime_check(musaMemcpyToSymbolAsync(meta_data, table, count * sizeof(uint64_t), 0, musaMemcpyHostToDevice, stream), "copy distributed metadata");',
                "}",
            ]
        return (
            source
            + "\n#include <tl_templates/musa/common/cython.h>\n"
            + "\n".join(
                [
                    'extern "C" const char* get_last_error() { return tl::cython::error; }',
                    'extern "C" int init() { tl::cython::error[0] = 0; return 0; }',
                    *initialize,
                    'extern "C" int call(' + ", ".join(arguments) + ") {",
                    "  tl::cython::error[0] = 0;",
                    *self.lines,
                    "  return 0;",
                    "}",
                ]
            )
        )
