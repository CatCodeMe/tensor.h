# Tensor库学习指南

本目录包含完整的学习材料，帮助你从零开始理解C语言tensor库的实现原理。

## 学习路径

### 推荐学习顺序

**方式一：理论优先（推荐给想要深入理解的同学）**
1. 先读[理论篇](theory/)：理解设计原理和为什么
2. 再读实现篇：理解如何实现
3. 最后看代码：理解具体实现

**方式二：实践优先（推荐给想要快速上手的同学）**
1. 先读实现篇：快速了解如何实现
2. 遇到不理解的地方，查阅理论篇
3. 通过实践加深理解

### 阶段一：基础概念理解

1. **[01_tensor_and_arr_structure.md](01_tensor_and_arr_structure.md)** - 理解Tensor和Arr结构
   - 配套练习：[practice_01_strides.c](practice_01_strides.c)
   - **理论补充**：[为什么需要Tensor？](theory/01_why_tensor.md)

2. **[02_neural_network_basics.md](02_neural_network_basics.md)** - 理解神经网络基础

3. **[03_loss_function.md](03_loss_function.md)** - 理解损失函数和优化
   - **理论补充**：[为什么需要自动梯度？](theory/02_why_autograd.md)

### 阶段二：自动梯度机制深入理解

4. **[04_autograd_chain_rule.md](04_autograd_chain_rule.md)** - 理解链式法则和反向传播
   - **理论补充**：[为什么需要自动梯度？](theory/02_why_autograd.md)

5. **[05_operations_implementation.md](05_operations_implementation.md)** - 理解各个操作的实现
   - **理论补充**：[为什么操作要这样实现？](theory/04_why_operations.md)

### 阶段三：完整训练流程理解

6. **[06_training_loop.md](06_training_loop.md)** - 理解训练循环

7. **[07_data_loading.md](07_data_loading.md)** - 理解数据加载和批处理

### 阶段四：代码实现细节深入

8. **[08_memory_management.md](08_memory_management.md)** - 理解内存管理

9. **[09_strides_advanced.md](09_strides_advanced.md)** - 理解Strides的高级应用
   - **理论补充**：[为什么需要Strides？](theory/03_why_strides.md)

### 阶段五：用其他语言重新实现

10. **[10_python_implementation.md](10_python_implementation.md)** - Python版本实现
    - Python代码：[python_tensor/](python_tensor/)

## 快速开始

1. **阅读README.md**（本文件）了解整体结构
2. **按顺序阅读**每个阶段的学习材料
3. **完成实践任务**加深理解
4. **运行代码**验证理解
5. **实现Python版本**巩固知识

## 文件说明

### 学习材料（Markdown文件）

- `01_*.md` - `10_*.md`: 各阶段的学习材料
- `theory/`: 理论篇（苏格拉底式问答）
  - `01_why_tensor.md` - 为什么需要Tensor？
  - `02_why_autograd.md` - 为什么需要自动梯度？
  - `03_why_strides.md` - 为什么需要Strides？
  - `04_why_operations.md` - 为什么操作要这样实现？
- 每个文件都包含：
  - 核心概念解释
  - 代码示例
  - 实践任务
  - 常见问题

### 代码文件

- `practice_01_strides.c`: Strides的实践练习
- `python_tensor/`: Python版本的完整实现

## 学习建议

1. **理论先行**：先理解"为什么"，再理解"如何做"（推荐阅读理论篇）
2. **循序渐进**：不要跳过基础概念，每个阶段都要扎实掌握
3. **动手实践**：每学一个概念都要写代码验证
4. **画图理解**：用计算图帮助理解数据流和梯度流
5. **对比学习**：对比C版本和Python版本
6. **测试驱动**：实现新功能时先写测试，确保正确性
7. **主动思考**：阅读理论篇时，主动思考问题，不要只是读答案

## 检查点

完成每个阶段后，检查是否达到以下目标：

### 阶段一检查点
- [ ] 能够解释什么是tensor
- [ ] 能够手动计算strides
- [ ] 理解神经网络的基本结构

### 阶段二检查点
- [ ] 能够手动计算简单计算图的梯度
- [ ] 理解每个操作的backward实现
- [ ] 能够解释backward函数的递归调用

### 阶段三检查点
- [ ] 能够运行训练代码
- [ ] 理解训练循环的每一步
- [ ] 能够解释参数更新的原理

### 阶段四检查点
- [ ] 理解所有代码的实现细节
- [ ] 能够修改代码添加新功能
- [ ] 理解内存管理机制

### 阶段五检查点
- [ ] 用Python实现完整的tensor库
- [ ] 能够训练MNIST模型
- [ ] 梯度计算正确性验证通过

## 预期时间

- **阶段一**：3-5天
- **阶段二**：5-7天
- **阶段三**：3-5天
- **阶段四**：5-7天
- **阶段五**：10-14天

**总计**：26-38天（根据个人基础调整）

## 资源链接

- [原始C代码](../tensor.h)
- [训练示例](../test.c)
- [CUDA版本](../tensor_cu.h)
- [Python实现](python_tensor/)

## 问题反馈

如果在学习过程中遇到问题：
1. 重新阅读相关章节
2. 运行代码验证理解
3. 查看常见问题部分
4. 对比C版本和Python版本的实现

祝你学习愉快！

