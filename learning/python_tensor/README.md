# Python版本的Tensor库

这是C语言tensor库的Python实现，用于学习和理解tensor库的工作原理。

## 文件结构

- `tensor.py`: Tensor类的核心实现
- `test_tensor.py`: 单元测试
- `train_mnist.py`: MNIST训练示例
- `README.md`: 本文件

## 安装依赖

```bash
pip install numpy torch torchvision
```

## 运行测试

```bash
python test_tensor.py
```

## 训练MNIST模型

```bash
python train_mnist.py
```

## 与C版本的对比

### 相同点

1. **核心概念**：Tensor结构、自动梯度、计算图
2. **操作实现**：mul, mean, matmul, relu, logsoftmax
3. **训练流程**：前向传播、反向传播、参数更新

### 不同点

1. **内存管理**：
   - C版本：手动管理内存（malloc/free）
   - Python版本：自动管理内存（垃圾回收）

2. **数组实现**：
   - C版本：手动实现shape和strides
   - Python版本：使用numpy数组

3. **代码简洁性**：
   - Python版本更简洁，易于理解
   - C版本更底层，性能更高

## 学习建议

1. **先理解C版本**：理解底层实现原理
2. **再看Python版本**：理解高级抽象
3. **对比学习**：找出相同点和不同点
4. **自己实现**：尝试用其他语言实现

## 扩展练习

1. 添加更多操作（add, sub, transpose等）
2. 实现优化器（SGD, Adam等）
3. 添加更多层（Conv2D, BatchNorm等）
4. 实现GPU加速（使用CuPy或PyTorch）

