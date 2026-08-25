# 阶段总结 01: 从“重复敲代码”转向“理解模型”

你现在的感觉是对的:

反复写 `DataLoader -> model -> loss -> optimizer -> train -> predict`，只能帮你熟悉流程，但不会自动让你会设计模型。

从现在开始，我们调整学习方式:

## 以后少重复写这些

- 构造 `DataLoader`
- 写完整 `train_one_epoch`
- 写完整 `train`
- 写完整 `predict`
- 写基础 accuracy

这些会逐步沉淀到 `curriculum/toolbox/`。

## 以后重点训练这些

1. 模型结构为什么这样设计
2. 每一层输入输出 shape 怎么变
3. 为什么选择某个模块
4. 这个模型适合什么数据
5. 如果任务变成二分类/多分类/回归，最后一层和 loss 怎么改

## 你已经接触过的模型地图

### MLP

适合:

- 表格特征
- 已经提取好的特征

核心:

```text
feature -> Linear -> ReLU -> Linear -> output
```

### CNN

适合:

- 局部模式
- 图像
- 一维信号局部波形

核心:

```text
signal/image -> convolution -> local features
```

### RNN / LSTM

适合:

- 时间序列
- 顺序信息明显的数据

核心:

```text
按时间读数据，保留隐藏状态
```

### Attention / Transformer

适合:

- 序列中远距离关系
- 全局依赖
- LLM 和很多现代模型

核心:

```text
每个位置都可以直接看其他位置
```

## 接下来的课程方式

每个新模型都按这个顺序学:

1. 先讲模型思想
2. 再看输入输出 shape
3. 再写模型 class
4. 最后用工具函数训练

这样你会把精力放到研究生最需要的能力上:

```text
读结构 -> 看 shape -> 改模块 -> 设计实验
```
