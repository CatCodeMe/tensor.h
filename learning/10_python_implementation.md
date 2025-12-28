# 阶段5：用Python重新实现Tensor库

## 目标

用Python重新实现C语言版本的tensor库，加深对实现原理的理解。

## 实现步骤

### 第1步：实现基础数据结构（已完成）

**文件**：`python_tensor/tensor.py`

**核心类**：`Tensor`

**关键属性**：
- `data`: numpy数组，存储前向传播的值
- `grad`: numpy数组，存储梯度
- `op`: 操作类型
- `prevs`: 前驱节点列表

**与C版本的对应**：
```c
// C版本
typedef struct Tensor {
    Arr* data;
    Arr* grad;
    int op;
    struct Tensor* prevs[MAX_PREVS];
    // ...
} Tensor;
```

```python
# Python版本
class Tensor:
    def __init__(self, data, requires_grad=True):
        self.data = np.array(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self.op = None
        self.prevs = []
```

### 第2步：实现基本操作（已完成）

#### mul（逐元素乘法）

**C版本**：
```c
Tensor* mul(Tensor* a, Tensor* b) {
    Tensor* t = create_zero_tensor(a->data->shape, a->data->ndim);
    for (int i = 0; i < a->data->size; i++) {
        t->data->values[i] = a->data->values[i] * b->data->values[i];
    }
    // ...
}
```

**Python版本**：
```python
@staticmethod
def mul(a: 'Tensor', b: 'Tensor') -> 'Tensor':
    result = Tensor(a.data * b.data, requires_grad=a.requires_grad or b.requires_grad)
    result.op = OpType.MUL
    result.prevs = [a, b]
    return result
```

**优势**：
- 使用numpy的广播，代码更简洁
- 自动处理不同shape的情况

#### matmul（矩阵乘法）

**C版本**：手动实现三重循环

**Python版本**：
```python
@staticmethod
def matmul(a: 'Tensor', b: 'Tensor') -> 'Tensor':
    result = Tensor(np.matmul(a.data, b.data), requires_grad=a.requires_grad or b.requires_grad)
    result.op = OpType.MATMUL
    result.prevs = [a, b]
    return result
```

**优势**：
- 使用numpy的优化实现，性能更好
- 代码更简洁

### 第3步：实现自动梯度系统（已完成）

**核心方法**：`backward()`

**C版本**：
```c
void backward(Tensor* t) {
    if (t->op == MUL) {
        mul_backward(t);
    } else if (t->op == MEAN) {
        mean_backward(t);
    }
    // ...
    for (int i = 0; i < t->num_prevs; i++) {
        backward(t->prevs[i]);
    }
}
```

**Python版本**：
```python
def backward(self):
    if not self.requires_grad:
        return
    
    if self.op == OpType.MUL:
        self._mul_backward()
    elif self.op == OpType.MEAN:
        self._mean_backward()
    # ...
    
    for prev in self.prevs:
        if prev.requires_grad:
            prev.backward()
```

**相同点**：
- 递归调用backward
- 根据op类型调用对应的backward函数

**不同点**：
- Python版本使用类方法，更面向对象
- 使用`requires_grad`标志控制是否需要梯度

### 第4步：实现训练流程（已完成）

**文件**：`python_tensor/train_mnist.py`

**训练循环**：
```python
for epoch in range(num_epochs):
    # 1. 选择一批数据
    batch_x_data, batch_y_data = get_random_batch(x_data, y_data, batch_size)
    batch_x = create_tensor(batch_x_data, requires_grad=False)
    batch_y = create_tensor(batch_y_data, requires_grad=False)
    
    # 2. 前向传播
    w1_out = Tensor.matmul(batch_x, w1)
    relu_out = Tensor.relu(w1_out)
    w2_out = Tensor.matmul(relu_out, w2)
    lout = Tensor.logsoftmax(w2_out)
    mul_out = Tensor.mul(lout, batch_y)
    loss = Tensor.mean(mul_out)
    
    # 3. 反向传播
    loss.grad = np.array([1.0])
    loss.backward()
    
    # 4. 更新参数
    w1.data -= w1.grad * learning_rate
    w2.data -= w2.grad * learning_rate
    
    # 5. 清零梯度
    w1.zero_grad()
    w2.zero_grad()
```

**与C版本对比**：
- 流程完全相同
- Python版本更简洁，易于理解

### 第5步：编写测试（已完成）

**文件**：`python_tensor/test_tensor.py`

**测试内容**：
1. 基本操作测试
2. 反向传播测试
3. 矩阵乘法测试
4. ReLU测试
5. LogSoftmax测试
6. 完整训练步骤测试

## 关键差异总结

### 1. 内存管理

**C版本**：
- 手动分配和释放内存
- 需要小心处理内存泄漏
- 性能更高

**Python版本**：
- 自动内存管理（垃圾回收）
- 不需要手动释放
- 更安全，但可能稍慢

### 2. 数组操作

**C版本**：
- 手动实现shape和strides
- 手动实现数组操作
- 更底层，更灵活

**Python版本**：
- 使用numpy数组
- 利用numpy的优化实现
- 更高级，更简洁

### 3. 代码风格

**C版本**：
- 过程式编程
- 函数式接口
- 更接近硬件

**Python版本**：
- 面向对象编程
- 类和方法
- 更接近数学表达

## 学习收获

通过用Python重新实现，你应该：

1. **理解核心概念**：
   - Tensor结构
   - 自动梯度
   - 计算图

2. **理解实现细节**：
   - Forward和Backward的实现
   - 梯度计算
   - 参数更新

3. **理解设计选择**：
   - 为什么这样设计
   - 不同实现的优缺点
   - 如何优化

## 扩展练习

### 练习1：添加更多操作

实现以下操作：
- `add`: 逐元素加法
- `sub`: 逐元素减法
- `transpose`: 转置
- `reshape`: 重塑

### 练习2：实现优化器

实现以下优化器：
- `SGD`: 随机梯度下降
- `Adam`: Adam优化器
- `RMSprop`: RMSprop优化器

### 练习3：添加更多层

实现以下层：
- `Linear`: 全连接层
- `Conv2D`: 卷积层
- `BatchNorm`: 批归一化层

### 练习4：性能优化

- 使用JIT编译（如Numba）
- 使用GPU加速（如CuPy）
- 实现内存池

## 下一步

完成Python实现后，你可以：

1. **对比学习**：找出C版本和Python版本的相同点和不同点
2. **性能测试**：比较两个版本的性能
3. **功能扩展**：添加更多功能
4. **其他语言**：尝试用其他语言实现（如Rust、Go等）

## 总结

通过这个学习计划，你应该已经：

- ✅ 理解了tensor库的核心概念
- ✅ 理解了自动梯度机制
- ✅ 理解了神经网络训练流程
- ✅ 理解了代码实现细节
- ✅ 能够用其他语言重新实现

恭喜你完成了整个学习计划！现在你已经深入理解了tensor库的实现原理，可以在此基础上继续学习和扩展。

