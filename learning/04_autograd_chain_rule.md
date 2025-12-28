# 阶段2.1：理解链式法则和反向传播

## 核心概念

### 为什么需要自动梯度计算？

**问题**：如何计算损失函数对参数的梯度？

**传统方法**：手动推导每个操作的梯度公式，然后手动实现

**自动梯度（Autograd）**：自动计算任意计算图的梯度

### 链式法则回顾

**数学基础**：如果 `y = f(g(x))`，那么：
```
dy/dx = (dy/dg) * (dg/dx)
```

**在神经网络中**：
```
L = loss(w1, w2)
w1 → x1 → x2 → x3 → x4 → L
```

要计算 `∂L/∂w1`，需要应用链式法则：
```
∂L/∂w1 = (∂L/∂x4) * (∂x4/∂x3) * (∂x3/∂x2) * (∂x2/∂x1) * (∂x1/∂w1)
```

### 计算图（Computation Graph）

**定义**：表示计算过程的图结构，节点是操作，边是数据流

**示例**：`loss = mean(mul(a, b))`

```
    a ──┐
        ├─→ mul ──→ mean ──→ loss
    b ──┘
```

**关键**：每个操作都知道如何计算自己的梯度（backward函数）

### Backward函数的工作原理

每个操作都有两个函数：
1. **Forward函数**：计算输出（前向传播）
2. **Backward函数**：计算梯度（反向传播）

**Backward函数的输入**：
- 输出的梯度（`out->grad`）
- 前驱节点的数据（`out->prevs[0]->data`等）

**Backward函数的输出**：
- 更新前驱节点的梯度（`out->prevs[0]->grad`等）

### 一个简单的例子：mul操作

#### Forward（前向传播）
```c
Tensor* mul(Tensor* a, Tensor* b) {
    Tensor* t = create_zero_tensor(a->data->shape, a->data->ndim);
    for (int i = 0; i < a->data->size; i++) {
        t->data->values[i] = a->data->values[i] * b->data->values[i];
    }
    // ... 设置op和prevs ...
    return t;
}
```

**数学表示**：`c = a * b`（逐元素相乘）

#### Backward（反向传播）
```c
void mul_backward(Tensor* out) {
    for (int i = 0; i < out->data->size; i++) {
        out->prevs[0]->grad->values[i] += out->grad->values[i] * out->prevs[1]->data->values[i];
        out->prevs[1]->grad->values[i] += out->grad->values[i] * out->prevs[0]->data->values[i];
    }
}
```

**数学推导**：
- 如果 `c = a * b`，那么：
  - `∂c/∂a = b`
  - `∂c/∂b = a`
- 根据链式法则：
  - `∂L/∂a = (∂L/∂c) * (∂c/∂a) = (∂L/∂c) * b`
  - `∂L/∂b = (∂L/∂c) * (∂c/∂b) = (∂L/∂c) * a`

**代码对应**：
- `out->grad->values[i]` = `∂L/∂c`
- `out->prevs[1]->data->values[i]` = `b`
- `out->prevs[0]->data->values[i]` = `a`

### 另一个例子：mean操作

#### Forward
```c
Tensor* mean(Tensor* t) {
    Tensor* m = create_zero_tensor((int[]){1}, 1);
    float s = 0.0f;
    for(int i = 0; i < t->data->size; i++) s += t->data->values[i];
    m->data->values[0] = s/t->data->size;
    // ...
    return m;
}
```

**数学表示**：`m = mean(t) = (t[0] + t[1] + ... + t[n-1]) / n`

#### Backward
```c
void mean_backward(Tensor* out) {
    for (int i = 0; i < out->prevs[0]->grad->size; i++) {
        out->prevs[0]->grad->values[i] += out->grad->values[0] / out->prevs[0]->data->size;
    }
}
```

**数学推导**：
- 如果 `m = mean(t) = sum(t) / n`，那么：
  - `∂m/∂t[i] = 1/n`（对每个元素）
- 根据链式法则：
  - `∂L/∂t[i] = (∂L/∂m) * (∂m/∂t[i]) = (∂L/∂m) * (1/n)`

**代码对应**：
- `out->grad->values[0]` = `∂L/∂m`
- `out->prevs[0]->data->size` = `n`
- 每个元素的梯度都是 `(∂L/∂m) / n`

### Backward函数的递归调用

查看 `backward` 函数的实现：

```c
void backward(Tensor* t) {
    // 1. 根据操作类型调用对应的backward函数
    if (t->op == MUL) {
        mul_backward(t);
    } else if (t->op == MEAN) {
        mean_backward(t);
    }
    // ... 其他操作 ...
    
    // 2. 递归调用前驱节点的backward
    for (int i = 0; i < t->num_prevs; i++) {
        backward(t->prevs[i]);
    }
}
```

**执行流程**：
1. 计算当前节点的前驱节点的梯度
2. 递归处理每个前驱节点
3. 直到到达叶子节点（没有前驱的节点）

### 完整的例子：loss = mean(mul(a, b))

**计算图**：
```
a ──┐
    ├─→ mul ──→ mean ──→ loss
b ──┘
```

**执行 backward(loss)**：

1. **loss节点**：
   - op = MEAN
   - 调用 `mean_backward(loss)`
   - 更新 `mul_out->grad` = `loss->grad / mul_out->size`

2. **mul_out节点**：
   - op = MUL
   - 调用 `mul_backward(mul_out)`
   - 更新 `a->grad` += `mul_out->grad * b->data`
   - 更新 `b->grad` += `mul_out->grad * a->data`

3. **a节点**：
   - op = -1（叶子节点）
   - 没有backward函数，停止递归

4. **b节点**：
   - op = -1（叶子节点）
   - 没有backward函数，停止递归

**结果**：`a->grad` 和 `b->grad` 都包含了损失函数对它们的梯度！

## 实践任务

### 任务1：手动计算梯度

给定：
- `a = [2, 3]`
- `b = [4, 5]`
- `c = mul(a, b) = [8, 15]`
- `loss = mean(c) = 11.5`
- `loss->grad = [1]`（损失对自身的梯度）

计算：
1. `c->grad`（通过mean_backward）
2. `a->grad`（通过mul_backward）
3. `b->grad`（通过mul_backward）

**答案**：
1. `c->grad = [0.5, 0.5]`（每个元素都是 1/2）
2. `a->grad = [2, 2.5]`（`c->grad * b`）
3. `b->grad = [1, 1.5]`（`c->grad * a`）

### 任务2：跟踪backward执行

对于计算图 `loss = mean(mul(relu(a), b))`，画出backward的执行顺序。

### 任务3：理解梯度累加

注意代码中使用 `+=` 而不是 `=`：
```c
out->prevs[0]->grad->values[i] += out->grad->values[i] * ...
```

**为什么**：因为一个tensor可能被多个操作使用，梯度需要累加。

**示例**：
```
    a ──┐
        ├─→ mul1 ──┐
    b ──┘          ├─→ add ──→ loss
    c ──┐          │
        ├─→ mul2 ──┘
    d ──┘
```

`a` 被 `mul1` 和 `mul2` 使用，所以梯度需要累加。

## 常见问题

### Q1: 为什么从loss开始反向传播？

**A**: 因为我们要计算损失函数对参数的梯度，所以从loss开始，沿着计算图反向传播。

### Q2: 为什么需要递归调用？

**A**: 因为计算图可能有任意深度，需要递归地处理每个节点。

### Q3: 梯度为什么要累加（+=）？

**A**: 如果一个tensor被多个操作使用，它的梯度来自多个路径，需要累加。

### Q4: 叶子节点的梯度如何初始化？

**A**: 叶子节点的grad初始化为0（通过`create_arr_zeros`），然后通过backward累加。

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解链式法则在梯度计算中的应用
- [ ] 理解backward函数的工作原理
- [ ] 理解递归调用backward的过程
- [ ] 能够手动计算简单计算图的梯度

然后可以进入阶段2.2：理解各个操作的实现细节。

