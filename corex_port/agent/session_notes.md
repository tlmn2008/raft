# raft → Iluvatar CoreX (ivcore11) 迁移记录

## 来源
- 仓库: https://github.com/rapidsai/raft.git ，默认分支 `main`
- 迁移起点 commit: `aa9a6d5083fb445cd1948e7e47053abb7736cb8f`（2026-07-21），版本 VERSION=26.10.00
- 性质: NVIDIA RAPIDS 出品的 CUDA 加速 ML/IR 基础算法与原语库；`cpp/` 为 header-only 模板库(可选编译共享库 libraft)，重度依赖 RMM、CCCL(thrust/cub/libcudacxx)、mdspan；构建走 build.sh / CMake + rapids-cmake + CPM。C++ 测试在 `cpp/tests`（GoogleTest + ctest）。本次按要求以 C++ 侧(cpp/)为主。

## CUDA 使用性质
- C++20 + `cuda_std_20`，大量 `__device__` 扩展 lambda、thrust/cub 算法、libcudacxx。
- 编译库对 `double`/FP64 做显式模板实例化（rmat/lanczos/randomized_svds 的 *_double.cu）。
- 依赖通过 rapids-cpm 联网拉取：CCCL 3.4.1、RMM 26.10、GTest 1.16、rapids_logger、spdlog、nvtx3。

## 环境
- SDK: `/usr/local/corex`（红线1 零改动），clang/clang++ 22.1.0 代替 nvcc，arch=ivcore11。
- `ixsmi` 报 Driver 4.5.0 / **CUDA Version 10.2**；SDK 头 `CUDA_VERSION=10020`。
- 硬件 2×BI-V150，按要求仅用 GPU1（`CUDA_VISIBLE_DEVICES=1`），未触碰 GPU0。
- 监控用 `ixsmi`。GPU 运行态最小 CUDA 程序（自建 hello.cu）在 GPU1 上正常输出、rc=0，确认运行链路可用。

## 适配内容（严格遵守 Failure Gate 与红线5 非侵入）
1. **CMake 版本墙（workaround-able，已解决）**：raft/rapids-cmake 要求 CMake≥4.0，CoreX 自带 3.31.8 直接 FATAL。低版本无法满足更高 minimum required。方案：用户空间 pip 装 cmake 4.4.0，整棵拷进 workspace(`/home/repos/_corex_toolchain/cmake`)，把 CoreX 3.31 的 ILUVATAR CUDA 模块移植进 4.4（`Compiler/ILUVATAR-CUDA.cmake`、`Clang(-CUDA).cmake`、`CMakeDetermineCUDACompiler/CompilerId/CompilerABI`、`Internal/CMakeCUDAFindToolkit`、`FindOpenMP`），并对 `CMakeCUDAArchitecturesValidate.cmake` 补 `ivcore11` 白名单。**注意：这套改动全在 workspace 工具链，不落入 raft 仓库、不改 /usr/local/corex。**
2. **OpenMP 墙（workaround-able，已解决）**：CoreX clang 无 libomp/omp.h。用系统 libomp-dev(llvm-18) 经 `CPATH/LIBRARY_PATH/LD_LIBRARY_PATH` 暴露即可，`Found OpenMP 5.1`。
3. **nvcc 专用 flag 墙（workaround-able，已解决，落入仓库 diff）**：corex clang 不识别 `--expt-extended-lambda`/`--expt-relaxed-constexpr`/`-Xcompiler=`/`-Xptxas`/`-Xfatbin`。在 `cpp/cmake/modules/ConfigureCUDA.cmake` 用 `if(CMAKE_CUDA_COMPILER_ID STREQUAL "ILUVATAR")` 条件保护：ivcore11 下去掉 `--expt-*`、跳过 fatbin 压缩、`-Xcompiler=<f>`→直接传 `<f>`、Debug 用 `-g/-rdynamic` 替 `-G/-Xptxas`。**NVIDIA/nvcc 默认路径逐字节不变（改动全在 else 之外的 ILUVATAR 分支）**。修复后 flag 类报错 150→0。
4. 上述 1–3 打通后，raft 全量 `cmake` configure 成功（CPM 成功拉取 CCCL/RMM/GTest 等），生成 Ninja 构建文件。

## 结果
- **overall_status = blocked**（存在未解决的 terminal 阻塞）。
- **compile_status = failed**：编译面上第三方依赖(spdlog/fmt/gtest/gmock/rapids_logger 共 ~41 TU) 与约 12/179 个纯 C++ 轻量 raft 测试 TU 编过；**0/10 编译库 TU、0/16 测试可执行文件**产出。
- **测试 0/0**：无任何测试可执行文件被链接，`ctest` 16 个目标全部 Not Run，`tests_run=0`。
- 编译面数字只落 `build/compile_surface.json`，绝不写入 `tests_*`。

## Failure Gate — 关键 terminal 阻塞
**cccl-3.4.1-requires-cuda12（terminal）**：raft 26.10 强依赖 CCCL 3.4.1，其 host/device 代码无条件使用 CUDA 12+ driver/runtime API（`CUtensorMap`、`CU_TENSOR_MAP_DATA_TYPE_*`、`cuTensorMapEncodeTiled`、`CUtensorMapSwizzle/Interleave/L2promotion/FloatOOBfill`、`cuLibraryGetGlobal/Managed`、`CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE`、`CU_EVENT_WAIT_DEFAULT`、`__cvta_generic_to_shared` 等），而 CoreX 为 CUDA 10.2、整 include 树无 `CUtensorMap`。真实复现：`compile_after_flagfix.log` 约 3932 处报错；并用 `CUtensorMap` shim 探针验证——补一个只级联出整片 CUDA 12 符号，非局部可补。CoreX 自带 Thrust 为 1.9.7，落后 raft 所需 3.4.1 三个大版本，无法替代；rapids-cpm 亦硬钉 CCCL 3.4.1，不存在同时兼容 raft-26.10 与 CUDA-10.2 的 CCCL 版本。属工具链代际鸿沟，红线1 禁改 SDK，故判定 terminal。

FP64/double 显式实例化为次级阻塞，被上述 CCCL 墙完全遮蔽，未能独立推进到 FP64 门控降级这一步。

## 上游可合并性
见 manifest `upstream_assessment`：ConfigureCUDA.cmake 的 flag 适配是完全条件保护的（`CMAKE_CUDA_COMPILER_ID STREQUAL "ILUVATAR"`），不回归 NVIDIA，`upstream_status=needs_guarding`（还需上游认可 ILUVATAR 这一 compiler id 约定）。真正让 raft 跑上 CoreX 的前提是 CoreX 提供 CUDA 12 代 SDK，超出源码适配范围。
