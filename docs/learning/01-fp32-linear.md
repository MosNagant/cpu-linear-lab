# 第一层学习日志 · 从一次乘法写到二维线性层

2026-11-26 完成了二维、单线程的 CPU FP32 线性层前向计算。C++ 接收按行连续存放的输入和权重，把结果写入调用者提供的输出数组。PyTorch 可以通过 `torch.ops.cpu_linear_lab.linear` 调用这个内核。[正式实现](../../src/linear.cpp) · [逐步写出的练习版](../../practice/linear.cpp)

## 从乘法到三个循环

1. **先算一个输出。** 循环变量 `i` 走过输入行的每个特征，用 `sum += input[i] * weight[i]` 累加乘积。一整行算完才加一次偏置。把每一项写到 `output[i]` 会把一个点积拆成多个值，只有一个输出位置时还会越界。
2. **给同一行算多个输出。** 每次外层的 `out` 变化，就让 `sum` 重新从零开始，换一组权重。每组有 3 个数时，第二组从 `weight[3 + i]` 读取，循环条件仍是 `i < 3`。
3. **换下一行输入。** 最外层的 `row` 选输入行。输入行从 `row * in_features` 开始，权重行从 `out * in_features` 开始，结果写到 `output[row * out_features + out]`。换行后仍复用同一份权重和偏置。

## 一次手算

输入的两行是 `[1, 2, -1]` 和 `[0, -2, 3]`。两行输入共用两组权重 `[2, -1, 3]`、`[1, 0, -2]`，对应偏置分别为 `0.5`、`-1`。输入和权重恰好都是 2×3，输出是 2×2。

| 输入行 | 使用第一组权重 | 使用第二组权重 |
| --- | ---: | ---: |
| `[1, 2, -1]` | −2.5 | 2 |
| `[0, -2, 3]` | 11.5 | −7 |

例如第二行的第一个输出写在 `output[2]`，其值为 `0×2 + (−2)×(−1) + 3×3 + 0.5 = 11.5`。如果把第二个偏置从 −1 改为 0，两行的第二个输出都会增加 1。

## 如何复现

在项目根目录运行正式实现的 C++ 测试，再编译练习版查看四个输出，最后用同一套断言检验练习版。

```sh
make test
mkdir -p build
c++ -std=c++17 -Iinclude practice/linear.cpp practice/demo.cpp -o build/linear_demo
./build/linear_demo
c++ -std=c++17 -Iinclude practice/linear.cpp tests/test_linear.cpp -o build/practice_test
./build/practice_test
```

两份实现都通过了手算示例、可选偏置和空维度测试。在输入特征数为零时，有偏置的输出等于偏置，无偏置的输出为零。演示程序依次打印 `-2.5`、`2`、`11.5`、`-7`。

按 [README](../../README.md) 安装依赖后，运行 PyTorch 对照测试。

```sh
source .venv/bin/activate
make check-torch
```

正式算子的输出在测试用例中与 `torch.nn.functional.linear` 数值一致，覆盖了单行、小批量、奇数维度、空维度和非连续视图。

下一层建立 FP32 性能基线。固定一份 4096×4096 的权重和线程数，分别测 1 行与 8 行输入的总延迟和平均每行耗时。[项目路线图](../../ROADMAP.md)
