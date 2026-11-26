# cpu-linear-lab

用 C++ 实现 PyTorch 的 CPU 线性层，研究同一份权重在单个输入和小批量输入下的性能。第一版提供单线程 FP32 参考实现、C++ 测试和 PyTorch 自定义算子。后续的 SIMD 和权重预打包实验都可以用这版校验结果。

从浮点参考实现到可替换 PyTorch 模型层的 INT8 算子，见[七层项目路线图](ROADMAP.md)。

2026-11-26 完成第一层。手算过程、三层循环的下标推导和测试命令收录在[第一层学习日志](docs/learning/01-fp32-linear.md)。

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
