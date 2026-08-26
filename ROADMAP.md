AI Infra / ML Systems 螺旋式学习计划
1. 我的长期目标

我是一个大二学生，目标是研究生继续深造，并希望研究生毕业后进入高水平 AI 公司、AI Lab 或核心技术团队，获得较高的职业上限和薪资。

我希望未来重点发展的方向包括：

AI Systems Engineer
AI Infra Engineer
GPU / CUDA Engineer
Deep Learning Systems Engineer
ML Systems Engineer
Inference Engineer
Performance Engineer

核心目标不是单纯“会用 AI”，而是逐渐建立：

编程能力 + 深度学习能力 + GPU 能力 + 系统能力 + 工程能力

最终形成比较高的技术壁垒。

2. 总体学习思想

整个学习过程采用：

螺旋式学习，而不是一次性线性学完。

每一个知识点都不断向更深层次推进：

第一轮：知道是什么
↓
第二轮：知道为什么
↓
第三轮：自己实现
↓
第四轮：做项目
↓
第五轮：阅读源码
↓
第六轮：性能分析
↓
第七轮：优化
↓
第八轮：进入更复杂的系统

例如学习 PyTorch：

PyTorch 基础
↓
Tensor / Model / Training
↓
GPU
↓
Autograd
↓
C++ Backend
↓
CUDA
↓
Profiling
↓
Performance Optimization

最终目标不是“学过很多知识”，而是：

同一个知识点不断向底层深入。

3. 总体路线

整个本科阶段的大方向：

Python
↓
NumPy
↓
Linux / Git
↓
PyTorch
↓
Deep Learning
↓
Transformer
↓
C++
↓
Computer Systems
↓
GPU Architecture
↓
CUDA
↓
PyTorch Internals
↓
Performance Engineering
↓
Distributed Computing
↓
Distributed Training
↓
Inference
↓
AI Systems
↓
AI Infra

可以分成以下几个阶段：

阶段 1：Python / 编程基础
↓
阶段 2：Linux / Computer Systems 基础
↓
阶段 3：PyTorch / Deep Learning
↓
阶段 4：Transformer
↓
阶段 5：C++
↓
阶段 6：GPU Architecture
↓
阶段 7：CUDA
↓
阶段 8：CUDA Performance Optimization
↓
阶段 9：PyTorch 底层
↓
阶段 10：AI Performance Engineering
↓
阶段 11：Distributed Computing
↓
阶段 12：Distributed Training
↓
阶段 13：Inference
↓
阶段 14：AI Systems / AI Infra
4. 第一阶段：Python 编程基础
4.1 Python 基础

需要掌握：

变量
数据类型
int
float
bool
str
list
tuple
dict
set
if / elif / else
for
while
break
continue
推导式
函数
参数
返回值
作用域
4.2 Python 进阶

学习：

文件操作
异常处理
类与对象
面向对象
继承
多态
魔术方法
模块
Package
import
虚拟环境
pip
requirements
4.3 Python 工程能力

学习：

项目目录设计
模块化
类型提示
Docstring
logging
Debug
单元测试
配置文件
命令行参数
Git
GitHub
README
基本代码规范
4.4 NumPy

掌握：

ndarray
Shape
dtype
Indexing
Slicing
Reshape
Transpose
Broadcasting
Vectorization
Matrix Operation
Random
Numerical Computing

重点理解：

为什么 NumPy 的向量化操作比 Python 循环更高效。

4.5 阶段目标

能够：

独立编写 Python 程序
阅读中等规模 Python 项目
修改已有项目
Debug
使用 Git
使用 NumPy 进行数据处理
在理解代码的情况下使用 AI 辅助编程

最终：

Python 应该成为工具，而不是最终学习目标。

5. 第二阶段：Linux 与计算机基础

AI Infra 最终会大量接触 Linux、服务器、GPU 和远程计算环境，因此需要尽早建立 Linux 基础。

5.1 Linux

学习：

Shell
pwd
cd
ls
cp
mv
rm
mkdir
grep
find
cat
head
tail
chmod
ps
top
htop
kill
df
du
free
ssh
scp
5.2 Linux 环境

理解：

Environment Variable
PATH
Process
Thread
CPU Usage
Memory Usage
Disk Usage
GPU Usage
Package Management

逐渐掌握：

conda
pip
apt
shell script
5.3 Computer Systems

逐渐理解：

CPU
CPU Core
Instruction
Cache
Pipeline
Parallelism
Memory
RAM
Cache
Memory Bandwidth
Memory Latency
Storage
SSD
HDD
File System
I/O
Process
Process
Thread
Context Switch
Concurrency
Network
TCP
UDP
IP
Port
Client / Server
5.4 阶段目标

能够：

熟练使用 Linux
通过 SSH 使用远程服务器
管理 Python 环境
查看 CPU / Memory / GPU
运行 AI 项目
定位基本系统问题

目标不是成为传统 Linux 运维人员，而是：

为 C++、CUDA、GPU 和 AI Systems 打基础。

6. 第三阶段：PyTorch

这是从“会 Python”进入“真正做 AI”的关键阶段。

6.1 Tensor

掌握：

Tensor
Shape
dtype
device
CPU
GPU
Indexing
Slicing
Reshape
View
Transpose
Permute
Broadcasting
Matrix Multiplication
6.2 PyTorch 核心

学习：

Dataset
DataLoader
nn.Module
Forward
Loss Function
Optimizer
Autograd
Backpropagation
Training Loop
Validation
Checkpoint
Save / Load Model
6.3 基础模型

依次学习：

MLP
↓
CNN
↓
RNN
↓
LSTM
↓
GRU

不要求每个模型都研究到论文级别。

重点理解：

模型如何被构建、训练、反向传播以及运行在 GPU 上。

6.4 GPU

建立：

Python
↓
PyTorch
↓
Tensor
↓
CPU / GPU

理解：

CPU Tensor
GPU Tensor
CUDA Device
Data Transfer
GPU Memory
6.5 项目

逐渐完成：

MLP
↓
CNN
↓
LSTM
↓
EEG Deep Learning

可以继续结合 EEG 科研方向，把 PyTorch 能力应用到实际科研中。

6.6 阶段目标

能够：

独立编写 PyTorch 模型
独立写 Training Loop
使用 GPU 训练
Debug 模型
分析训练过程
保存和加载模型
阅读 PyTorch 项目代码
7. 第四阶段：Deep Learning 深入

从“会使用 PyTorch”逐渐进入“理解深度学习”。

7.1 神经网络

学习：

Activation Function
Initialization
Batch Normalization
Layer Normalization
Dropout
Residual Connection
7.2 优化

学习：

SGD
Momentum
Adam
AdamW
Weight Decay
Learning Rate
Learning Rate Scheduler
Warmup
Gradient Clipping
7.3 训练问题

理解：

Overfitting
Underfitting
Gradient Vanishing
Gradient Explosion
Data Imbalance
Training Instability
Distribution Shift
7.4 实验能力

培养：

Experiment Design
Ablation Study
Hyperparameter Tuning
Evaluation
Error Analysis
Reproducibility
Experiment Logging
7.5 性能意识

开始关注：

Training Time
GPU Memory
GPU Utilization
CPU Utilization
Data Loading
Batch Size

逐渐思考：

为什么这个模型准确率高？

以及：

为什么这个模型运行得慢？

7.6 阶段目标

达到：

不仅能够让模型跑起来，还能够解释模型为什么有效、为什么训练失败、为什么运行缓慢，以及如何定位问题。

8. 第五阶段：Transformer

Transformer 是现代 AI 系统的重要基础，需要理解它的计算过程，并开始把模型与 GPU 联系起来。

8.1 Attention

学习：

Query
Key
Value
Scaled Dot-Product Attention
Self-Attention
Cross-Attention
Multi-Head Attention
8.2 Transformer

学习：

Embedding
Positional Encoding
Transformer Block
FFN
Residual Connection
LayerNorm
Encoder
Decoder
Causal Mask
8.3 自己实现

逐渐完成：

Softmax
↓
Attention
↓
Multi-Head Attention
↓
Transformer Block
↓
Mini Transformer
8.4 重点思考

需要逐渐思考：

Attention 到底进行了什么计算？
哪些计算适合 GPU？
哪些部分消耗显存？
哪些部分消耗计算资源？
为什么 Transformer 对 GPU 需求很高？
为什么 Attention 会成为性能问题？
8.5 阶段目标

建立：

模型计算 → GPU 计算

之间的联系。

这一步是进入 GPU / CUDA / AI Infra 的重要桥梁。

9. 第六阶段：C++

AI Infra 方向不能长期只依赖 Python，需要逐渐掌握 C++。

9.1 C++ 基础

学习：

Syntax
Variable
Function
Class
Object
Pointer
Reference
Memory
Array
String
Vector
Map
STL
Template
Smart Pointer
RAII
9.2 C++ 工程能力

学习：

CMake
Build System
GDB
Debug
Git
Compiler
Linker 基础
9.3 并发

学习：

Thread
Mutex
Lock
Condition Variable
Basic Concurrency
9.4 阶段目标

不需要成为传统 C++ 专家。

重点目标：

能够阅读、理解、修改和编写 AI Systems、CUDA、PyTorch 底层相关 C++ 代码。

10. 第七阶段：GPU Architecture

这是进入 AI Infra 最重要的阶段之一。

10.1 CPU vs GPU

理解：

CPU
GPU
Serial Computing
Parallel Computing

重点理解：

为什么 AI 计算特别适合 GPU。

10.2 GPU Architecture

学习：

GPU Architecture
SM
CUDA Core
Tensor Core
Warp
Thread
Block
Grid
10.3 GPU Memory

理解：

Register
↓
Shared Memory
↓
L1 Cache
↓
L2 Cache
↓
Global Memory

学习：

Memory Bandwidth
Memory Latency
Memory Access
Cache
Data Movement
10.4 性能模型

开始理解：

Compute Bound
Memory Bound
Memory Bandwidth
Compute Throughput
Occupancy
10.5 阶段目标

看到一个 AI 程序时，不再只是思考：

“这个模型是什么？”

而开始思考：

“这个模型在 GPU 上到底进行了什么计算？”

11. 第八阶段：CUDA

正式开始 GPU 编程。

11.1 CUDA 基础

学习：

CUDA
Kernel
Thread
Block
Grid
Thread Index
Kernel Launch
Memory Management
Synchronization
11.2 CUDA Memory

学习：

Global Memory
Shared Memory
Constant Memory
Registers
11.3 CUDA 编程

逐渐实现：

Vector Add
↓
Matrix Multiplication
↓
Reduction
↓
Convolution
↓
Attention
11.4 CUDA 项目方法

每个项目都遵循：

理解算法
↓
CPU 实现
↓
CUDA 实现
↓
Benchmark
↓
分析性能
↓
优化
11.5 阶段目标

能够：

自己写基础 CUDA Kernel
理解线程组织
理解 GPU Memory
理解同步
分析 Kernel 性能
12. 第九阶段：CUDA Performance Optimization

从“会写 CUDA”进入“会优化 CUDA”。

12.1 Warp

学习：

Warp
Warp Scheduling
Warp Divergence
12.2 Memory Optimization

学习：

Memory Coalescing
Shared Memory
Bank Conflict
Cache
Memory Access Pattern
12.3 Execution Optimization

学习：

Occupancy
Synchronization
CUDA Streams
Asynchronous Execution
Kernel Launch Overhead
12.4 Profiling

学习：

Benchmark
Profiling
Performance Analysis

逐渐使用：

PyTorch Profiler
Nsight Systems
Nsight Compute
12.5 项目

例如：

Naive Matrix Multiplication
↓
CUDA Matrix Multiplication
↓
Memory Optimization
↓
Shared Memory Optimization
↓
Profiling
↓
Benchmark
12.6 阶段目标

能够回答：

为什么一个 CUDA Kernel 慢？

慢在哪里？

应该优化计算还是内存？

GPU 为什么没有跑满？

13. 第十阶段：PyTorch 底层

把：

PyTorch
+
C++
+
CUDA

真正连接起来。

13.1 执行链路

理解：

Python API
↓
PyTorch Tensor
↓
Autograd
↓
C++ Backend
↓
CUDA Kernel
↓
GPU
13.2 学习内容
Autograd
Computational Graph
Tensor Storage
Tensor Memory
CUDA Execution
PyTorch Backend
C++ Extension
Custom Operator
Custom CUDA Kernel
13.3 项目

逐渐实现：

PyTorch Operation
↓
C++ Extension
↓
CUDA Kernel
↓
Benchmark
↓
Optimization
13.4 阶段目标

理解：

一个看似简单的 PyTorch 操作，背后到底经过了什么。

14. 第十一阶段：AI Performance Engineering

开始真正形成 AI Infra 思维。

14.1 性能指标

学习：

Latency
Throughput
FLOPs
Memory Bandwidth
GPU Utilization
CPU Utilization
Memory Usage
14.2 数据类型

理解：

FP32
FP16
BF16
INT8
Mixed Precision
Quantization
14.3 优化

学习：

Kernel Optimization
Memory Optimization
Computation Optimization
Kernel Fusion
Memory Reuse
Data Transfer Optimization
14.4 性能分析

面对一个运行很慢的 AI 程序时：

程序
↓
CPU？
↓
Memory？
↓
GPU？
↓
Kernel？
↓
Communication？
↓
Synchronization？

逐层寻找瓶颈。

14.5 阶段目标

形成一个重要思维：

性能优化不是凭感觉找哪里慢，而是通过 Profiling 找到瓶颈，再针对瓶颈优化。

15. 第十二阶段：Distributed Computing

AI 系统从单 GPU 逐渐进入多 GPU。

15.1 分布式基础

学习：

Distributed System
Communication
Synchronization
Network
RPC
Fault Tolerance
15.2 AI Distributed

学习：

Data Parallelism
Model Parallelism
Multi-GPU
Multi-Node

逐渐理解：

Single GPU
↓
Multi GPU
↓
Multi Node
↓
GPU Cluster
15.3 Communication

理解：

Communication Cost
Synchronization Cost
Bandwidth
Latency
Collective Communication
15.4 阶段目标

理解：

多个 GPU 是如何协同完成一个 AI 任务的。

16. 第十三阶段：Distributed Training
16.1 基础技术

学习：

DDP
Gradient Synchronization
AllReduce
Collective Communication
NCCL
16.2 进一步学习

学习：

FSDP
Tensor Parallelism
Pipeline Parallelism
Data Parallelism
Model Parallelism
16.3 系统问题

理解：

Distributed Data Loading
Communication Bottleneck
Compute / Communication Overlap
Checkpoint
Fault Tolerance
Scaling
16.4 核心问题

需要逐渐能够回答：

为什么 GPU 数量增加以后，训练速度不一定线性增加？

GPU 之间如何通信？

什么情况下通信会成为瓶颈？

如何提高 GPU Cluster 利用率？

17. 第十四阶段：Inference

开始研究模型运行阶段。

17.1 Inference 基础

学习：

Inference
Autoregressive Inference
KV Cache
Memory Management
Attention
Batching
Continuous Batching
17.2 性能

重点关注：

Latency
Throughput
GPU Utilization
Memory Usage
Cost
17.3 Optimization

学习：

Quantization
KV Cache Optimization
Kernel Optimization
Memory Optimization
Batch Optimization
17.4 Serving

学习：

Model Serving
API
Load Balancing
Scaling
Monitoring

逐渐了解：

vLLM
TensorRT-LLM
Triton
17.5 阶段目标

理解完整链路：

Model
↓
Inference Engine
↓
GPU
↓
Server
↓
Users

并能够从以下角度分析系统：

延迟
吞吐
显存
GPU 利用率
成本
18. 第十五阶段：AI Systems / AI Infra

最终把前面的所有内容连接起来。

18.1 核心方向

学习：

AI Runtime
Inference Engine
Model Serving
GPU Resource Management
Memory Management
Scheduling
Distributed Training
Distributed Inference
Performance Optimization
Monitoring
Fault Tolerance
18.2 完整 AI 系统

最终理解：

AI Model
↓
PyTorch
↓
Runtime / Compiler
↓
CUDA
↓
GPU
↓
Distributed System
↓
Inference Engine
↓
Serving
↓
Users
18.3 最终能力

能够从多个层次分析 AI 系统：

Model
↓
Framework
↓
Runtime
↓
Compiler
↓
Kernel
↓
GPU
↓
Network
↓
Distributed System
↓
Serving

最终不再只是思考：

“这个模型效果怎么样？”

而是能够进一步思考：

“这个模型为什么这么慢？”

“显存为什么这么高？”

“GPU 为什么没有跑满？”

“多 GPU 为什么扩展效率下降？”

“如何优化 Kernel？”

“如何降低 Inference Latency？”

“如何提高吞吐？”

19. 项目路线

不要通过单纯看教程完成学习。

项目应该随着学习逐渐深入。

第一层项目
Python Project
↓
NumPy Project
↓
数据处理 Project
第二层项目
MLP
↓
CNN
↓
LSTM
↓
EEG Deep Learning
第三层项目
Attention
↓
Transformer
↓
Mini Transformer
第四层项目
C++ Project
↓
Multi-thread Project
↓
Performance Project
第五层项目
CUDA Vector Add
↓
CUDA Matrix Multiplication
↓
CUDA Reduction
↓
CUDA Convolution
↓
CUDA Attention
第六层项目
Naive CUDA Kernel
↓
Profiling
↓
Optimization
↓
Benchmark
第七层项目
PyTorch Operation
↓
C++ Extension
↓
CUDA Operator
↓
Performance Optimization
第八层项目
Single GPU
↓
Multi GPU
↓
DDP
↓
Distributed Training
第九层项目
Model
↓
Inference
↓
Optimization
↓
Serving
↓
Monitoring
第十层项目

最终尝试完成一个完整的：

AI Systems / AI Infra 项目

例如：

Model
↓
Inference Engine
↓
GPU Optimization
↓
Batching
↓
Multi-GPU
↓
Serving
↓
Performance Monitoring
20. 科研路线

目前已有 EEG + Deep Learning 科研基础，可以继续作为科研主线。

20.1 科研能力

逐渐提升：

论文阅读
↓
代码复现
↓
实验设计
↓
Ablation
↓
Error Analysis
↓
模型改进
↓
论文写作
20.2 EEG 方向

逐渐深入：

EEG
↓
Deep Learning
↓
Transformer
↓
Time-Series Model
↓
Self-Supervised Learning
↓
Foundation Model
20.3 科研与就业

科研方向：

EEG / AI Research

就业方向：

AI Systems / AI Infra

二者通过：

PyTorch
+
Deep Learning
+
Transformer
+
GPU
+
Systems

连接起来。

这样可以避免：

科研做一套东西，就业又完全重新学一套东西。

21. AI 辅助学习方式

可以使用 Codex / ChatGPT 等 AI 工具辅助学习。

但是使用方式需要逐渐升级。

第一阶段

让 AI：

解释代码
帮助 Debug
解释报错
生成简单练习
检查代码
第二阶段

让 AI：

帮助设计项目
检查代码结构
分析性能
给出测试方案
帮助阅读源码
第三阶段

让 AI：

带着自己阅读大型项目
分析 PyTorch 源码
分析 CUDA 项目
分析性能瓶颈
辅助阅读论文
第四阶段

逐渐做到：

自己思考
↓
自己设计
↓
自己实现
↓
AI 辅助 Debug
↓
AI 辅助优化

而不是：

让 AI 写完
↓
自己复制
↓
运行
↓
成功

最终目标：

让 AI 成为自己的技术放大器，而不是技术拐杖。

22. 学习每个知识点的标准

以后学习任何知识，都尽量经过以下层次：

Level 1：知道是什么
↓
Level 2：知道为什么
↓
Level 3：能够自己实现
↓
Level 4：能够用于项目
↓
Level 5：能够 Debug
↓
Level 6：能够分析性能
↓
Level 7：能够阅读源码
↓
Level 8：能够优化

例如 CUDA：

知道 CUDA 是什么
↓
知道 Kernel 是什么
↓
自己写 Kernel
↓
完成 CUDA 项目
↓
Debug Kernel
↓
Profiling
↓
阅读 CUDA / PyTorch 代码
↓
优化 Kernel
23. 学习内容优先级
第一优先级：必须扎实
Python
PyTorch
Deep Learning
Linux
C++
GPU
CUDA
第二优先级：重点深入
Computer Systems
PyTorch Internals
GPU Architecture
CUDA Optimization
Performance Engineering
Distributed Computing
Distributed Training
Inference
第三优先级：逐渐拓展
AI Runtime
Compiler
Model Serving
GPU Scheduling
Distributed Inference
AI Infrastructure
Large-scale Systems
24. 最终能力结构

最终希望形成：

                         AI Engineer
                              │
              ┌───────────────┴───────────────┐
              ↓                               ↓
            Model                           System
              │                               │
       Deep Learning                       Linux
       PyTorch                             C++
       Transformer                         GPU
       Computer Vision                     CUDA
       Time Series                         Distributed
       AI Research                         Inference
              │                               │
              └───────────────┬───────────────┘
                              ↓
                     AI Systems / AI Infra

最终希望具备：

编程
Python
C++
Git
Linux
AI
PyTorch
Deep Learning
Transformer
Computer Vision
Time Series
Model Training
GPU
GPU Architecture
CUDA
CUDA Kernel
GPU Memory
Tensor Core
Performance Optimization
Systems
Computer Systems
Concurrency
Distributed Systems
Multi-GPU
Multi-Node
Communication
AI Infra
Runtime
Inference
Serving
Scheduling
Memory Management
Distributed Training
Distributed Inference
Performance Engineering
Research
Paper Reading
Reproduction
Experiment
Ablation
Error Analysis
Paper Writing
25. 最终成长路线

整个本科阶段最终形成：

Python
↓
NumPy
↓
Linux / Git
↓
PyTorch
↓
Deep Learning
↓
Transformer
↓
C++
↓
Computer Systems
↓
GPU Architecture
↓
CUDA
↓
CUDA Optimization
↓
PyTorch Internals
↓
Performance Engineering
↓
Distributed Computing
↓
Distributed Training
↓
Inference
↓
AI Systems
↓
AI Infra

研究生阶段继续向：

AI Systems
        ↓
┌───────┼────────┐
↓       ↓        ↓
GPU    Infra    Model Systems
↓       ↓        ↓
CUDA   Runtime  Efficient AI
↓       ↓        ↓
Kernel Serving  Inference
        ↓
   Large-scale AI

进行深入。

26. 最终目标

最终不要把目标定义成：

“我要学会某一个框架。”

也不要定义成：

“我要会做几个 AI 项目。”

而应该逐渐形成这样的能力：

我能够理解一个 AI 模型是如何计算的，能够使用 PyTorch 实现它，能够分析它在 GPU 上的运行过程，能够使用 CUDA 优化它，能够使用 C++ 与底层系统交互，能够将它扩展到多 GPU，并最终将它部署成一个高性能 AI 系统。

最终形成：

模型
↓
代码
↓
框架
↓
Runtime
↓
Kernel
↓
GPU
↓
通信
↓
分布式系统
↓
Inference
↓
AI Infrastructure

这条路线的核心不是追逐某一个短期热点，而是：

不断向 AI 的底层和系统层深入，建立真正需要较长时间才能形成的技术壁垒。

27. 给 Codex 的执行原则

在实际学习过程中，不要一次性把所有内容全部学完。

应该根据当前能力动态推进：

当前知识
↓
小型练习
↓
自己写代码
↓
Debug
↓
小项目
↓
复盘
↓
进入下一层

每进入一个新阶段，都应该适当回到前面的知识：

Python
↘
PyTorch
  ↘
    CUDA
      ↘
        PyTorch Internals
          ↘
            AI Systems

让知识形成交叉连接，而不是一个个孤立的知识点。

Codex 在协助学习时应该遵循
不要直接把完整答案全部给出。
优先通过问题引导理解。
需要写代码时，让我尽可能自己先写。
我的代码出现问题时，优先指出思路问题，再给修改建议。
可以使用 AI 帮助 Debug，但不能让我形成完全依赖 AI 写代码的习惯。
每学习一个重要知识点，都尽量安排一个小练习。
每完成一个阶段，都安排一个能够综合使用前面知识的项目。
项目应该逐渐增加复杂度。
不要为了学习而学习，要尽量让知识与实际 AI 工程联系起来。
当我已经掌握一个知识点时，不要重复讲最基础的内容，而是推动我进入下一层。
当我出现明显基础薄弱时，应该暂时回退到基础进行补强。
学习过程中不断建立“模型 → 框架 → 系统 → GPU → 分布式 → AI Infra”的联系。
最终目标不是成为只会调用 API 的 AI 使用者，而是成为能够理解、实现、调试、优化 AI 系统的工程师。
28. 最终方向
本科阶段
↓
扎实编程
↓
掌握 PyTorch
↓
做好 AI 科研
↓
学习 C++
↓
理解计算机系统
↓
深入 GPU
↓
掌握 CUDA
↓
学习性能优化
↓
理解分布式
↓
学习 Inference
↓
进入 AI Systems / AI Infra
↓
研究生继续深入
↓
形成 GPU + AI + Systems 的复合技术壁垒

最终希望自己不是“懂一点 Python、懂一点深度学习、懂一点 CUDA”的人，而是能够把 Model、Framework、GPU、Kernel、System、Distributed Computing 和 AI Infra 真正串起来的人。