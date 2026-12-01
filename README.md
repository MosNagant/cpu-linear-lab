# cpu-linear-lab

用 C++ 实现 CPU 线性层，研究同一份权重在单个输入和小批量输入下的性能。目前已串通 FP32 参照、INT8 量化、权重预打包、Arm NEON、PyTorch 模块和 Transformer 前馈演示，并提供 Linux Docker 测试环境。

从浮点参考实现到可替换 PyTorch 模型层的 INT8 算子，见[七层项目路线图](ROADMAP.md)。

## 当前进度

| 节点 | 状态 | 可运行的成果 |
| --- | --- | --- |
| 第一层 · FP32 参考算子 | 2026-11-26 完成 | C++ 三层循环、手算测试、PyTorch 接入和练习程序 |
| 第二层 · 性能基线 | 2026-12-01 完成 | 原生 C++ 和 PyTorch 调用的计时程序，覆盖 1 行及 8 行输入，报告预热后 20 次采样的统计结果 |
| 第三层 · INT8 参考实现 | 2026-12-01 C++ 节点完成 | 按行量化、INT32 乘加、浮点还原、误差演示和边界测试 |
| 第四层 · 权重预打包 | 2026-12-01 完成 | 4×16 分块、尾部补零、独立权重对象、准备成本与回本次数 |
| 第五层 · Arm 向量优化 | 2026-12-01 完成 | widening NEON / DotProd、INT32 精确对照、真实硬件性能表 |
| 第六层 · PyTorch 模块 | 2026-12-01 完成 | `CpuInt8Linear`、任意前导维度、权重复用与 checkpoint 往返 |
| 第七层 · 模型与 Docker | 2026-12-01 完成 | Transformer 前馈演示和双架构 Linux Docker 验收通过 |

每个节点验收时，在本文件记录完成日期、入口命令、关键代码的含义、测试结果和下一节点。节点完成表示代码和测试通过，讲解按示例逐步展开。源码链接对应当前实现，性能表注明测量日期和机器环境。

第一层的手算过程、三层循环的下标推导和测试命令收录在[第一层学习日志](docs/learning/01-fp32-linear.md)。

## 第一课：用 C++ 算出一个输出元素

输入 `X` 的形状是 `[M, K]`，权重 `W` 是 `[N, K]`，输出 `Y` 是 `[M, N]`。输入第 `m` 行与权重第 `n` 行做点积，再加上可选的 `bias[n]`，就得到 `Y[m, n]`。两个数组都按行连续存储，所以计算 `X × Wᵀ` 时可以直接读取权重的第 `n` 行。

从测试中的一个元素开始。输入行是 `[1, 2, -1]`，权重行是 `[2, -1, 3]`，偏置是 `0.5`。点积加偏置得到 `1×2 + 2×(-1) + (-1)×3 + 0.5 = -2.5`。

在仓库根目录运行：

```sh
make test
```

Linux 需要支持 C++17 的编译器和 GNU Make，macOS 可用 Xcode Command Line Tools。Make 会打印编译命令，并执行生成的 `build/test_linear`。成功时会看到 `All C++ linear tests passed`。

对照 [C++ 实现](src/linear.cpp) 和[手算测试](tests/test_linear.cpp)，找出上面三个乘积在内层循环中的位置。可把测试中的第一个偏置从 `0.5f` 换为 `1.5f`，先预测哪两个输出会变，再改预期结果、运行测试。

## 从 PyTorch 调用同一个内核

[PyTorch 适配层](pytorch/linear_op.cpp) 把二维 CPU FP32 张量交给同一个 C++ 内核，并注册为 `torch.ops.cpu_linear_lab.linear`。它支持推理、可选偏置和非连续视图。非连续张量会先转换为连续布局。

以下命令使用 Python 3.9–3.11 的虚拟环境。从 PyPI 安装 Ninja 后，保持该环境处于激活状态，让 PyTorch 能找到编译工具。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "setuptools<82" ninja numpy
```

在 Linux 上安装 CPU 版 PyTorch：

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
```

在 Apple Silicon macOS 上安装：

```sh
python -m pip install torch==2.7.1
```

再运行：

```sh
make check-torch
```

首次运行会在 `build/torch-extensions/` 编译扩展。脚本逐项对照 `torch.nn.functional.linear`，覆盖单行、小批量、奇数维度、空维度、带偏置和不带偏置的输入。阅读[对照脚本](pytorch/check_linear.py)可以看到 Python 如何传入张量、调用 C++ 和校验输出。

## 第二课 · 1 行和 8 行的 FP32 耗时

### 先用 C++ 测自己的算子

在项目根目录运行：

```sh
make test
make bench-cpp
```

`make bench-cpp` 编译并执行 [benchmarks/linear_bench.cpp](benchmarks/linear_bench.cpp)，直接调用正式的 `linear_forward()`。程序按顺序准备数据、预热、计时和汇总。

先看数据空间。输入最多 8 行，每行 4096 个数；权重有 4096 行，每行也有 4096 个数。权重共占 64 MiB。

```cpp
std::vector<float> input(max_rows * in_features);
std::vector<float> weight(out_features * in_features);
```

`std::vector<float>` 管理连续的浮点数空间，括号里给出元素个数。它自动分配和释放内存，适合装下这里的大数组。`input.data()` 取到第一个元素的地址，刚好可以传给之前学过的 `const float* input`。随机种子固定为 42，输入在 [-1, 1] 中采样，权重在 [-1/√K, 1/√K] 中采样，偏置为零。同一份权重分别处理 1 行和 8 行输入。

每组输入先运行 3 次预热，接着记录 20 次调用。读代码时先看计时循环的内部：

```cpp
const auto start = std::chrono::steady_clock::now();
cpu_linear_lab::linear_forward(input.data(), weight.data(), bias.data(),
                              output.data(), rows, in_features, out_features);
const auto end = std::chrono::steady_clock::now();
const std::chrono::duration<double, std::milli> elapsed = end - start;
samples.push_back(elapsed.count());
```

两个时间点夹住一次算子调用，`end - start` 得到时长，`duration<double, std::milli>` 将时长表示为带小数的毫秒。`push_back()` 把这次读数追加到 `samples`。输入初始化、输出空间分配、采样结果的保存和打印都安排在计时区间外。输出数组在多次调用间复用。

预热让程序先执行几次，再观察持续运行的耗时。缓存、CPU 频率和系统调度仍可能影响每次读数，因此保留多次采样。程序把读数排序，用中位数代表典型耗时，用 P25 和 P75 展示中间 50% 的分布范围。20 次采样时，中位数是排好序的第 10 与第 11 个数的平均值。P25/P75 在相邻样本之间线性插值。

### 本次 C++ 验收结果

2026-12-01 在 Apple M5 Pro、macOS 26.6、Apple Clang 21.0 上运行，编译选项为 `-O2 -Wall -Wextra -Wpedantic -std=c++17`。C++ 内核单线程执行，每种行数预热 3 次、采样 20 次。以下是一轮实测。

| 输入行数 | 中位数（ms） | P25（ms） | P75（ms） | 平均每行（ms） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7.789 | 7.759 | 7.801 | 7.789 |
| 8 | 62.059 | 61.706 | 62.331 | 7.757 |

这里的 `median ms` 回答“这批输入一共需要多久”，`ms/row` 回答“这批输入平均每行需要多久”。8 行总耗时约为 1 行的 7.97 倍，两组的平均每行耗时接近。当前 `row` 循环对每行都完整执行一次内部点积，这次观察与接近线性的耗时增长一致。进一步定位硬件瓶颈需要后续实验。

程序最后会打印输出元素之和 `checksum`，让算出的结果被读取。在相同数据和编译环境下，它也方便观察结果是否重复。正式实现与练习版的 C++ 断言测试已通过，PyTorch 对照测试也通过。本节点的验收针对可运行的计时程序和统计结果。

### 再从 PyTorch 发起相同形状的计算

在项目根目录激活上面的环境，运行：

```sh
source .venv/bin/activate
make bench
```

[计时脚本](pytorch/bench_linear.py)复用同一份 4096×4096 FP32 权重，1 行输入取自 8 行输入的首行。C++ 扩展与 `F.linear` 共用同一份输入、权重和偏置，先校验输出，各预热 3 次，再交替顺序各测 20 次。计时范围包括 Python 调用、CPU 计算和输出分配释放，扩展编译和输入准备在计时前完成。Python 程序的输入使用正态分布；原生 C++ 基准使用均匀分布。两份程序的计时边界和输入分布都有差异，分析框架额外开销时需要进一步统一实验条件。

2026-11-27 在 Apple M5 Pro 上的单次基线如下。环境为 macOS 26.6、PyTorch 2.7.1、Apple Clang 21.0，扩展使用 `-O2`，PyTorch 和底层数学库按单线程配置。中间 50% 的范围为第 25 至第 75 百分位。

| 实现 | 输入行数 | 整次调用中位数（ms） | 中间 50%（ms） | 平均每行（ms） |
| --- | ---: | ---: | ---: | ---: |
| C++ 参考实现 | 1 | 7.797 | 7.758–7.831 | 7.797 |
| C++ 参考实现 | 8 | 61.318 | 61.189–61.489 | 7.665 |
| PyTorch `F.linear` | 1 | 0.553 | 0.540–0.581 | 0.553 |
| PyTorch `F.linear` | 8 | 1.573 | 1.551–1.606 | 0.197 |

2026-12-01 重新运行 `make bench` 后，两种实现的大矩阵输出比较通过，容差设置为 `rtol=1e-4`、`atol=1e-5`。不同的浮点累加顺序会带来小幅数值差异。上表保留 2026-11-27 的首次结果，后续性能变化需要在相同输入、编译条件和计时边界下重新测量。

## 第三课 · 用 INT8 表示输入和权重

本层从 C++ 参考实现开始。运行下面的演示，可以看到第一层那组数据如何转换为整数，以及四个输出发生了多少变化。

```sh
make demo-int8
make test-int8
```

入口是 [practice/int8_demo.cpp](practice/int8_demo.cpp)，量化和整数计算位于 [src/int8_linear.cpp](src/int8_linear.cpp)，接口约定写在 [int8_linear.h](include/cpu_linear_lab/int8_linear.h)。

### 先把一个数存成整数

本项目选用对称量化，零点为 0。每行取一个缩放比例 `scale`，用一个 8 位整数保存数值，用这个比例解释它代表多大的浮点数。量化关系可以写成 `浮点数 ≈ 整数 × scale`，将它代入点积后，整数累加结果需要乘回输入和权重的两个比例。[量化矩阵乘法推导](https://github.com/google/gemmlowp/blob/master/doc/quantization.md)

每行的规则如下。这里使用对称的 [-127, 127] 范围，`std::round` 在正好半整数时向远离零的方向舍入，例如 0.5 变成 1，-0.5 变成 -1。

```text
scale = 这一行最大绝对值 / 127
q = clamp(round(原始值 / scale), -127, 127)
还原值 = q × scale
```

输入第一行是 [1, 2, -1]，所以 `scale = 2 / 127 ≈ 0.015748`。

| 原始值 | 除以 scale | 舍入后的整数 | 乘回 scale 后约等于 |
| --- | ---: | ---: | ---: |
| 1 | 63.5 | 64 | 1.007874 |
| 2 | 127 | 127 | 2 |
| -1 | -63.5 | -64 | -1.007874 |

整数只保存了离散的档位，这就是误差的来源。每行输入使用一个比例，每组权重也使用自己的比例。全零行的比例取 1，整数全为 0；极小数的比例至少取最小正 FP32 值，防止除数变成 0。

下面这两行是量化的核心。前面的循环已经找到这一行的最大绝对值并算出比例。

```cpp
const float rounded = std::round(input[start + i] / scale);
values[start + i] = static_cast<std::int8_t>(std::clamp(rounded, -127.0f, 127.0f));
```

`std::int8_t` 表示 8 位有符号整数；`std::clamp` 把数值限制在指定区间；`static_cast` 明确地把舍入后的数存成整数。打印 `int8_t` 时会先转成 `int`，使终端显示数值。

### 沿用三层循环计算

`row`、`out`、`i` 的职责和第一层相同。内层循环把量化后的输入与权重逐项相乘，累加到 `std::int32_t sum`。一个乘积就可能超过 INT8 的范围，因此用 32 位整数保存累加值。之后按输入行和输出通道选取比例，还原为浮点数并加偏置。

```cpp
double value = static_cast<double>(sum) * input_scales[row] * weight_scales[out];
if (bias != nullptr) {
    value += bias[out];
}
output[row * out_features + out] = static_cast<float>(value);
```

这里用 `double` 进行中间的比例乘法，帮助保留极小或极大比例下的结果，最终输出是 FP32。权重可以提前量化一次，每次有新的输入时重新量化输入。4096×4096 的 INT8 权重值占 16 MiB，此外还要保存 4096 个 FP32 比例，约 16 KiB。

### 本节点的验收

2026-12-01 在本机运行演示，输入、权重和偏置沿用第一层例子，实测结果如下。

| 输出位置 | FP32 结果 | INT8 还原结果 |
| --- | ---: | ---: |
| output[0] | -2.500000 | -2.484190 |
| output[1] | 2.000000 | 2.031558 |
| output[2] | 11.500000 | 11.492064 |
| output[3] | -7.000000 | -7.000000 |

这组数据的最大绝对误差为 0.031558，相对 L2 误差为 0.002614，约 0.2614%。相对 L2 用输出差值的平方和除以参考值的平方和，再开平方。测试为这组固定数据设置最大绝对误差小于 0.05、相对 L2 小于 0.01 的回归门槛。不同模型的精度需要在对应数据上继续评估。

整数计算接口支持每个点积最多 131071 项，以保证任何 INT8 输入组合都能在 INT32 范围内累加。测试还覆盖全零输入、零权重通道、奇数和非方形尺寸、有无偏置、空维度、舍入边界，以及极端尺度和整数累加上限。量化时会拒绝 NaN/Inf 输入，非空点积要求比例有限且为正，检查在写输出前完成。`make test` 已包含 INT8 测试，现有 Ubuntu CI 会通过这个入口执行。本机的完整 C++ 测试、AddressSanitizer、UndefinedBehaviorSanitizer 和原有 FP32 PyTorch 对照均已通过。

本层交付 C++ 标量参考实现和数值误差验收。第六层展示 PyTorch 模块，第七层报告完整调用的性能。

## 第四层 · 把权重按 4×16 分块

运行 `make test-packed`，阅读 [packed_int8.cpp](src/packed_int8.cpp) 的 `pack_int8_weight()` 和 [PackedInt8Weight](include/cpu_linear_lab/packed_int8.h)。权重的存储形状是 `[ceil(N/4), ceil(K/16), 4, 16]`。每一块先放第一个输出通道的 16 个权重，再放另外三个通道各自的 16 个权重。这样一组输入可以供四个输出通道复用。

实际尺寸不足 4 个通道或 16 个特征时，空出的权重位置填零。`PackedInt8Weight` 持有自己的 `vector` 和比例数组，构造时完成量化和打包，调用者可以销毁原始浮点权重。之后通过只读访问器复用权重，生命周期由对象管理。

2026-12-01 本机功能测试已通过，覆盖打包位置、补零、原权重销毁后的所有权以及多次输入复用。打包后的标量计算使用同一份 INT8 输入，和独立 INT64 点积参照精确一致。

## 第五层 · Arm NEON 整数内核

`packed_int8_accumulate()` 支持标量和 NEON 路径，产生 INT32 输出，随后 `restore_int8_output()` 乘回比例并加偏置。NEON 路径位于 [accumulate_neon](src/packed_int8.cpp)，在 AArch64 构建时启用。其他架构的自动选择使用标量路径。

`vld1q_s8` 一次读 16 个整数。如果编译目标声明 `__ARM_FEATURE_DOTPROD`，使用 `vdotq_s32` 直接完成整数点积累加。其余 AArch64 构建使用 `vmull_s8` 生成 16 位乘积，再用 `vpadalq_s16` 扩宽并加到 32 位累加器，最后横向求和。先扩宽再相加能正确处理 `-128 × -128` 的极值。最后不足 16 个输入时，复制到补零的小数组再读取。

DotProd 的选择由编译目标决定。Mac 本轮默认目标支持该指令，通用 AArch64 构建可以使用 widening 路径，x86 构建使用标量路径。本机的 SIMD 测试及 ASan/UBSan 检查已通过，包括 131071 项累加上限、K/N 尾部和随机极值，NEON 与 INT64 参照逐元素一致。

### 打包与内核的实测

运行 `make bench-packed`。2026-12-01 在 Apple M5 Pro / Apple Clang 21.0 / `-O2` 上测量，单线程、种子 42、预热 3 次、采样 15 次。以下三种实现都接收同一份量化数据并产生 INT32 累加值，计时覆盖内核调用。

| K / N | 输入行数 | 行连续 C++ INT8（ms） | 打包后标量（ms） | 打包后 NEON DotProd（ms） |
| --- | ---: | ---: | ---: | ---: |
| 4096 / 4096 | 1 | 0.243167 | 3.381250 | 0.177291 |
| 4096 / 4096 | 8 | 1.979875 | 26.828583 | 1.364833 |
| 17 / 1025 | 1 | 0.002375 | 0.003792 | 0.000709 |
| 17 / 1025 | 8 | 0.014375 | 0.028417 | 0.005459 |

表中为中位数，命令同时打印 P25/P75。4096×4096 的 DotProd 中间 50% 范围分别为 0.175312–0.180021 ms 和 1.348729–1.400104 ms。行连续 C++ 循环也受到编译器自动向量化影响，本机生成的汇编中能看到 `sdot`。单行时打包后的 DotProd 比这条基线快约 1.37 倍。打包后的标量版本需要额外的下标和分块处理，其性能也完整记录在表里。

初版 widening NEON 在同一大矩阵上的单行耗时约 0.340 ms，当时行连续 C++ 约 0.245 ms。测量后加入 DotProd 路径，才得到上表的改进。这个过程说明需要把每次优化和有效基线放在同一硬件上比较。

4096×4096 权重的纯重排中位数为 2.051 ms，从 FP32 量化并构造权重对象的准备时间为 15.148 ms。INT8 权重值占 16,777,216 字节，比例占 16,384 字节。以已经量化的行连续 INT8 为起点，纯重排成本按 `ceil(重排耗时 / 每次内核节省)` 计算，1 行约需 32 次调用、8 行约需 4 次调用摊平。完整模块的转换成本另见第七层。

K=17、N=1025 时，原始 INT8 权重占 17,425 字节，补齐后的打包权重占 32,896 字节，另有 4,100 字节比例。尾部补齐会带来存储开销，布局选择需要同时观察时间与空间。

## 第六层 · 在 PyTorch 中替换 Linear

激活虚拟环境后运行 `make check-int8`。模块实现是 [CpuInt8Linear](pytorch/cpu_int8_linear.py)，C++ 接口注册在 [int8_op.cpp](pytorch/int8_op.cpp)。

```python
import torch
from pytorch.cpu_int8_linear import CpuInt8Linear

layer = torch.nn.Linear(512, 2048).eval()
quantized = CpuInt8Linear.from_float(layer, backend="auto")
with torch.inference_mode():
    result = quantized(torch.randn(1, 8, 512))
```

输出形状为 `[1, 8, 2048]`。模块将最后一维前面的尺寸视为多行输入，支持非连续视图。转换时量化并打包权重，前向调用复用同一块权重，只量化新的输入。输入、比例和输出使用 CPU FP32，乘加使用 INT8/INT32。

权重、比例和偏置注册为模块缓冲区，随 `state_dict()` 保存。checkpoint 还记录格式版本、输入输出维度和是否带偏置，加载前会检查元数据和缓冲区类型。

```python
torch.save(quantized.state_dict(), "linear-int8.pt")
restored = CpuInt8Linear(512, 2048, bias=True, backend="auto")
restored.load_state_dict(torch.load("linear-int8.pt", map_location="cpu", weights_only=True))
```

2026-12-01 本机通过二维、三维、一维、非连续和空输入测试，验证多次前向复用权重，以及 checkpoint 保存加载后输出一致。固定随机用例的最大绝对误差为 0.010231，相对 L2 为 0.006633。测试也覆盖正负 0.5 两侧相邻浮点数的舍入。模块用于推理，带梯度输入应在 `torch.no_grad()` 或 `torch.inference_mode()` 中执行。

## 第七层 · Transformer 前馈模块与 Linux 容器

激活虚拟环境后运行：

```sh
make check-all
make demo-model
make demo-model MODEL_ARGS="--features 4096 --hidden 4096"
```

[transformer_demo.py](examples/transformer_demo.py) 创建一个带 LayerNorm、两层 Linear、GELU 和残差连接的前馈模块。输入维度为 512，中间维度为 2048。演示先用固定随机种子初始化模块，再复制模块并替换 `fc1`，用相同输入比较两个版本。这是一个随机初始化的模型计算模块，误差指标衡量这组输入上的数值变化。

程序分别记录转换权重的时间、`fc1` 的调用延迟和完整前馈模块的延迟。每种形状取 1 个或 8 个输入位置，每项调用预热 3 次、测量 20 次，交替两种实现的先后顺序。局部提速影响整块计算的程度，可以通过这两组计时观察。

### 模型中的实测收益与边界

2026-12-01 在同一台 Apple M5 Pro 上运行，CPU 单线程配置，PyTorch 2.7.1，C++ 扩展 `-O2` 且启用 DotProd。表内为完整 Python 调用中位数，包含输入量化、临时空间分配和输出还原。

| 输入维度 / 中间维度 | 行数 | FP32 fc1（ms） | INT8 fc1（ms） | FP32 整块（ms） | 替换后的整块（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 / 2048 | 1 | 0.0231 | 0.0290 | 0.0679 | 0.0712 |
| 512 / 2048 | 8 | 0.1428 | 0.1535 | 0.2955 | 0.3070 |
| 4096 / 4096 | 1 | 0.5324 | 0.2041 | 1.0962 | 0.7587 |
| 4096 / 4096 | 8 | 1.5454 | 1.3961 | 3.2048 | 3.2226 |

大矩阵单行输入时，fc1 快约 2.61 倍，整块快约 1.44 倍。整块耗时的 P25–P75 从 1.0841–1.1237 ms 变为 0.7512–0.7782 ms。8 行情况下整块分布分别为 3.1747–3.4610 ms 和 3.1858–3.3217 ms，这次测量没有显示稳定的整体收益。小尺寸模块的 INT8 完整调用稍慢，局部内核的收益需要覆盖量化和接口开销后，才会体现在模型上。

大矩阵的 fc1 权重、比例和偏置缓冲共 16,809,984 字节，原 FP32 参数占 67,125,248 字节。一次转换实测为 17.469 ms。按单行 fc1 的中位数节省估算，约需 54 次调用摊平这次转换。整块相对 L2 误差在单行和 8 行时分别为 0.001768 和 0.001878。模型使用随机初始化权重，这些误差描述本次数值实验。

Linux 环境定义在 [Dockerfile](Dockerfile)，基于 Python 3.11 / Debian Bookworm，安装 C++ 编译器和固定版本的 CPU PyTorch。镜像从源代码开始构建，默认执行 `make check-all`。

```sh
docker build -t cpu-linear-lab .
docker run --rm cpu-linear-lab
```

`.dockerignore` 排除本地虚拟环境、编译输出和编辑器状态。[GitHub Actions](.github/workflows/cpu.yml) 使用 Ubuntu x86_64 和 ARM64 原生 runner，分别构建相同 Dockerfile，再在新容器中执行所有 C++、PyTorch 和模型测试。runner 标签来自 [GitHub 官方列表](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)。本机没有 Docker 运行时，容器验证在远程 runner 执行，实测性能表来自本机原生进程。

2026-12-01 最终代码提交 `49384cc` 已在两种架构的干净容器里构建并通过全部测试。Apple Silicon 本机同时通过 NEON 整数对照与模型测试，七层代码验收完成。[双架构 CI 记录](https://github.com/MosNagant/cpu-linear-lab/actions/runs/46618104798)

## 从模型倒着读代码

| 阅读顺序 | 代码入口 | 要追踪的事情 |
| --- | --- | --- |
| 1 | [FeedForward.forward](examples/transformer_demo.py) | 一个输入依次经过哪些层，`fc1` 替换发生在哪里 |
| 2 | [CpuInt8Linear.forward](pytorch/cpu_int8_linear.py) | 权重如何保存在模块里，每次输入怎样交给 C++ |
| 3 | [packed_linear](pytorch/int8_op.cpp) | 张量形状如何展开，INT8 输入和 INT32 累加空间在哪里分配 |
| 4 | [restore_int8_output](src/packed_int8.cpp) | 整数结果如何变回浮点，并加上偏置 |
| 5 | [accumulate_neon / accumulate_scalar](src/packed_int8.cpp) | 同一个点积怎样用两种实现算出相同整数结果 |
| 6 | [pack_int8_weight / PackedInt8Weight](src/packed_int8.cpp) | 权重在内存里如何重排，哪一个对象持有它 |
| 7 | [quantize_rows](src/int8_linear.cpp) | 原始浮点数怎样变成整数和比例 |
| 8 | [linear_forward](src/linear.cpp) | 回到第一层的三层循环，对照完整数学关系 |

每次阅读一层，都可以运行对应测试、改变一个小输入并观察结果。C++ 测试关注布局和整数计算，PyTorch 测试关注张量接口和状态保存，模型演示展示整个调用链。
