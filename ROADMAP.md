# CPU INT8 线性层项目路线图

## 最终演示

在一个小型 PyTorch Transformer 前馈模块里，把其中一层 `nn.Linear` 换成我们写的 `CpuInt8Linear`。给原版和替换版输入相同的张量，展示输出偏差、权重占用、单层延迟和整个模块的延迟。演示覆盖每次输入 1 行和 8 行数据，前者对应单条序列的一个 token，后者用来观察多个输入复用同一份权重时的表现。

当前已经实现下面的 PyTorch INT8 模块接口，具体的模型替换示例见 `examples/transformer_demo.py`。

```python
block.eval()
with torch.inference_mode():
    reference = block(x)
    block.fc1 = CpuInt8Linear.from_float(block.fc1)
    result = block(x)
```

## 七层工作与验收

| 层 | 要实现的功能 | 完成时拿什么验收 | 预计剩余工时 |
| --- | --- | --- | --- |
| 1 · 浮点参考实现 | C++ 单线程计算点积并加偏置，允许从 PyTorch 调用 | 已完成。手算用例和 PyTorch 对照测试均已通过，Ubuntu CI 能执行两组测试 | 已完成 |
| 2 · 性能基线 | 原生 C++ 基准与 PyTorch 对照脚本。输入行数为 1、8，输入与输出维度均为 4096 | 2026-12-01 完成。README 已记录运行命令、环境、计时边界、中位数与 P25/P75，正确性检查通过 | 已完成 |
| 3 · INT8 参考实现 | 权重按输出通道量化，输入按行动态量化，用 32 位整数累加，按各自比例还原并加偏置 | 2026-12-01 C++ 节点完成。手算例最大绝对误差 0.031558、相对 L2 0.002614，零值、奇数和空维度、舍入及溢出边界测试通过 | 已完成 |
| 4 · 权重预打包 | 4×16 布局、尾部补零、RAII 权重对象、重复调用复用 | 打包布局和所有权测试通过，README 记录准备时间、实际字节数与回本次数 | 已完成 |
| 5 · Arm CPU 优化 | widening NEON 与编译目标支持时的 DotProd 路径 | INT32 与 INT64 参照精确对照、ASan/UBSan 通过；M5 Pro 真机计时已记录 | 已完成 |
| 6 · PyTorch 模块 | `CpuInt8Linear.from_float()`，`[..., K]` 输入、缓冲区复用和有版本的 checkpoint | 一维/二维/三维、非连续和空输入、保存加载、无效状态与舍入边界测试通过 | 已完成 |
| 7 · 模型集成、Linux 与 Docker | Transformer 前馈模块替换，Dockerfile、双架构 Ubuntu CI | 模型两组尺寸的误差与整层延迟已记录，Ubuntu x86_64 和 ARM64 容器全部测试通过 | 已完成 |

截至 2026-12-01，七层代码与验收已经完成。README 提供从模型调用、PyTorch 接口、整数内核到量化函数的逆向阅读顺序，并保留每层的运行方法和性能边界。[双架构容器测试记录](https://github.com/MosNagant/cpu-linear-lab/actions/runs/46618104798)

## 第 7 层的 Docker 练习

1. 写一份 `Dockerfile`，声明 Linux 基础镜像、C++ 编译器、Make、Python 和 CPU 版 PyTorch。用 `.dockerignore` 排除本机的 `.venv/` 和 `build/`，确保容器能从项目源码开始构建。
2. 用 `docker build` 构建镜像，再用 `docker run --rm` 启动一次性容器。让默认命令编译算子并执行测试，失败时能进入容器查看编译器版本和报错。
3. 在 Ubuntu x86_64 和 ARM64 runner 上，从干净检出执行同一套容器构建和测试。本机 Apple Silicon 用于原生 NEON 实测。比较 CPU 性能时使用对应架构的原生机器。[Docker 多平台构建文档](https://docs.docker.com/build/building/multi-platform/)

## 性能报告需要回答的问题

- **省掉的时间花在哪里？** 分别测已量化数据上的内核、包含输入量化和结果还原的完整线性层、包含其他运算的整个前馈模块。横向比较 PyTorch FP32 时，同时给出精度和权重占用。判断向量化收益时，比较同精度的 C++ 标量版和 NEON 版。
- **准备权重划不划算？** 分开记录一次性的转换成本和每次调用的延迟。若一次转换需要 10 毫秒、每次节省 0.2 毫秒，就需要 50 次调用才能摊平。这组数字只演示算法，报告填写实测值。如果某种形状每次调用都更慢，就明确记录该结果。
- **单个输入与一批输入为什么表现不同？** 冻结权重并改变输入行数，在同一台机器上记录多轮耗时。比较不同阶段所占时间，用证据辨别权重读取、输入量化和乘加的影响。

## 面向 Intel 的第二个后端

后续可沿用同一个 PyTorch 接口、量化格式和测试集，增加 x86 向量内核。根据可获得的 Intel 实机选择其支持的指令，并独立设计适合这条内核的打包布局。在这台机器上重新比较标量与 x86 优化版，记录 CPU 型号和指令集。当前 x86 使用通用 C++ 路径，Arm 使用 NEON 路径。

框架注册可以对照 [PyTorch 自定义 C++ 算子教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。权重打包与 Arm 计算内核的接口划分可以对照 [Arm KleidiAI](https://github.com/ARM-software/kleidiai)。
