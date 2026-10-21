"""Independent native SDK references, without TileLang template headers."""


def sdk_math(dtype, lanes, expression, form="vv", symbol="packed_math_sdk"):
    width = 2 if lanes % 4 else 4
    scalar = {"float32": "float", "float16": "__half", "bfloat16": "__mt_bfloat16"}[dtype]
    vector = {"float32": "float", "float16": "__half", "bfloat16": "__mt_bfloat16"}[dtype] + str(width)
    pair = "__half2" if dtype == "float16" else "__mt_bfloat162"
    fields = "xyzw"[:width]

    def constructors(value):
        return ", ".join(value.format(i=i) for i in range(width))

    def arithmetic(name):
        if dtype == "float32":
            scalar_op = {"add": "+", "sub": "-", "mul": "*"}[name]
            fallback = f"return V{{{', '.join(f'a.{f} {scalar_op} b.{f}' for f in fields)}}};"
        elif width == 2:
            return f"return __h{name}2(a, b);"
        elif name == "sub":
            return "return V{" + ", ".join(f"__hsub(a.{f}, b.{f})" for f in fields) + "};"
        else:
            fallback = f"""
  {pair} ap[2], bp[2], result[2];
  __builtin_memcpy(ap, &a, sizeof(a));
  __builtin_memcpy(bp, &b, sizeof(b));
  for (int i = 0; i < 2; ++i) result[i] = __h{name}2(ap[i], bp[i]);
  V value; __builtin_memcpy(&value, result, sizeof(value)); return value;
"""
        native = f"return ::{name}(a, b);"
        if dtype == "bfloat16" and name == "mul":
            # SDK 5.3 lacks a public BF16 x4 multiply wrapper.
            native = (
                """
#if __has_builtin(__musa_mul_b_bst4_vv)
  using Packed = __bf16 __attribute__((ext_vector_type(4)));
  Packed av, bv;
  __builtin_memcpy(&av, &a, sizeof(a));
  __builtin_memcpy(&bv, &b, sizeof(b));
  auto result = __musa_mul_b_bst4_vv(av, bv);
  V value; __builtin_memcpy(&value, &result, sizeof(value)); return value;
#else
"""
                + fallback
                + "\n#endif"
            )
        if name == "sub":
            return fallback
        return "\n#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310\n" + native + "\n#else\n" + fallback + "\n#endif\n"

    op = {
        "add": "sdk_add(av, bv)",
        "sub": "sdk_sub(av, bv)",
        "mul": "sdk_mul(av, bv)",
        "nested": f"sdk_sub(sdk_mul(sdk_add(av, V{{{constructors('S(1.5)')}}}), bv), av)",
        "cancel": f"sdk_add(sdk_mul(av, bv), V{{{constructors('S(-1)')}}})",
        "mul_add": "sdk_add(sdk_mul(av, bv), cv)",
    }[expression]
    if dtype == "float32" and expression == "mul" and form in ("sv", "vs"):
        # Preserve the scalar source just as develop's codegen does.
        scalar_arg = "a[0]" if form == "sv" else "b[0]"
        vector_arg = "bv" if form == "sv" else "av"
        op = f"sdk_scalar_mul({scalar_arg}, {vector_arg})"
    scalar_mul = ""
    if dtype == "float32":
        fallback = ", ".join(f"a * b.{field}" for field in fields)
        scalar_mul = f"""
__device__ __forceinline__ V sdk_scalar_mul(S a, V b) {{
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  return ::mul(a, b);
#else
  return V{{{fallback}}};
#endif
}}
"""
    ai = "0" if form in ("sv", "ss") else "base + (offset + {i}) * stride"
    bi = "0" if form in ("vs", "ss") else "base + (offset + {i}) * stride"
    return f"""
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
#include <musa_burst.h>
#endif
namespace packed_sdk {{
using S = {scalar}; using V = {vector};
__device__ __forceinline__ V sdk_add(V a, V b) {{ {arithmetic("add")} }}
__device__ __forceinline__ V sdk_sub(V a, V b) {{ {arithmetic("sub")} }}
__device__ __forceinline__ V sdk_mul(V a, V b) {{ {arithmetic("mul")} }}
{scalar_mul}
__device__ __forceinline__ void run(const void *ap, const void *bp, const void *cp,
                                   void *op, int base, int stride, int size) {{
  auto a = static_cast<const S *>(ap), b = static_cast<const S *>(bp);
  auto out = static_cast<S *>(op) + size;
  for (int offset = 0; offset < {lanes}; offset += {width}) {{
    V av{{{constructors("a[" + ai + "]")}}};
    V bv{{{constructors("b[" + bi + "]")}}};
    {("auto c = static_cast<const S *>(cp); V cv{" + constructors("c[base + (offset + {i}) * stride]") + "};") if expression == "mul_add" else ""}
    auto result = {op};
    {" ".join(f"out[base + (offset + {i}) * stride] = result.{field};" for i, field in enumerate(fields))}
  }}
}}
}} // namespace packed_sdk
__device__ __forceinline__ void {symbol}(const void *a, const void *b, const void *c,
                                        void *out, int base, int stride, int size) {{
  packed_sdk::run(a, b, c, out, base, stride, size);
}}
"""
