# Tilelang Musa Develop Guide

## 构建方式
```Shell
# 进入仓库主目录
cd $tilelang_musa

# 构建 Debug 版本
pip install -e . -v --no-build-isolation -C cmake.build-type=Debug

# 构建 Release 版本
pip install -e . -v --no-build-isolation

# 构建 whl 包
python -m build
```

## commit 约定
- 架构相关的公共 commit message 使用 `musa:` 前缀。
- 针对某个架构 `mp*` 的 commit message 使用 `mp*:` 前缀，如`mp31:`。
- 架构无关的 commit message 使用 `tilelang:` 前缀。
- commit message 统一使用小写字母。

## 测试约定
- 公共测试用例放在 `testing/musa/common`，使用 `@tilelang.testing.requires_musa` 约束。
- 架构相关测试用例放在 `testing/musa/mp_*`, 使用 `@tilelang.testing.requires_musa_compute_version_eq` 约束。

## 接口约定
- 架构特性原则上只能调用 mtcc 提供的 MUSA C 接口，不能依赖 mutlass/mute；如果 mtcc 暂未提供对应的 MUSA C 接口，可以临时调用 builtin 并加上注释说明。
- `__MUSA_ARCH__` 用于设备端代码判断当前编译架构，例如 device template、`__device__` 函数、设备指令选择和 warp size 判断；`__MUSA_ARCH_LIST__` 用于编译入口判断本次编译目标，例如是否 include 架构头文件或声明模板入口，不用于设备端执行分支。
- device template 按 `src/tl_templates/musa/common/`、`src/tl_templates/musa/mp_*` 组织；公共能力放在 `common`，架构专属能力放在对应的 `mp_*`。
- MUSA backend 的适配应保持后端隔离，原则上只修改 MUSA 专属代码和测试，MUSA backend 可以复用 `src/transform`、`src/op`、`tilelang/transform` 等现有的后端无关公共接口，但不得为了适配 MUSA 而迁移或修改 TileLang 公共逻辑，也不得直接依赖 `src/cuda`、`src/rocm`、`tilelang/cuda`、`tilelang/rocm` 等其他 backend 的专属 pass、builtin 或 frontend helper，需要参考其他 backend 的专属实现时，应复制或重新实现到 `src/musa`、`tilelang/musa` 等 MUSA 专属目录，并且命名风格更改为 MUSA 风格。
- 新增或修改对用户公开的接口时，须在同一 commit 中同步补充或更新接口文档：MUSA 公共接口放在 `docs/musa/common/`，MP31 特定接口放在 `docs/musa/mp31/`。按接口类别优先扩展已有文档，每个接口使用 `##` 标题，说明接口签名、功能、参数、返回值、使用注意事项和使用示例。适用范围由目录及参数说明体现，不在签名代码块中重复标注；示例应给出必要的输入、存储分配、同步顺序及预期结果；新增文档时同步更新 `docs/musa/README.md` 索引。接口文档只描述用户使用方式，不包含内部实现细节。
