# 阶段2.2：理解各个操作的实现

本文档详细解释tensor库中每个操作的forward和backward实现。

## 1. mul（逐元素乘法）

### Forward实现

```c
Tensor* mul(Tensor* a, Tensor* b) {
    Tensor* t = create_zero_tensor(a->data->shape, a->data->ndim);
    for (int i = 0; i < a->data->size; i++) {
        t->data->values[i] = a->data->values[i] * b->data->values[i];
    }
    t->op = MUL;
    t->num_prevs = 2;
    t->prevs[0] = a;
    t->prevs[1] = b;
    return t;
}
```

**理解**：
- 逐元素相乘：`c[i] = a[i] * b[i]`
- 要求 `a` 和 `b` 的shape相同
- 设置 `op = MUL` 和 `prevs` 用于反向传播

### Backward实现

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
  - `∂L/∂a = (∂L/∂c) * b`
  - `∂L/∂b = (∂L/∂c) * a`

**代码对应**：
- `out->grad->values[i]` = `∂L/∂c`
- `out->prevs[1]->data->values[i]` = `b`
- `out->prevs[0]->data->values[i]` = `a`

## 2. mean（平均值）

### Forward实现

```c
Tensor* mean(Tensor* t) {
    Tensor* m = create_zero_tensor((int[]){1}, 1);
    float s = 0.0f;
    for(int i = 0; i < t->data->size; i++) s += t->data->values[i];
    m->data->values[0] = s/t->data->size;
    m->op = MEAN;
    m->num_prevs = 1;
    m->prevs[0] = t;
    return m;
}
```

**理解**：
- 计算所有元素的平均值
- 输出是标量（shape = [1]）
- `mean = sum(values) / size`

### Backward实现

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
  - `∂L/∂t[i] = (∂L/∂m) * (1/n)`

**理解**：每个元素的梯度都是 `(∂L/∂m) / n`，即平均分配。

## 3. relu（ReLU激活函数）

### Forward实现

```c
Tensor* relu(Tensor* inp) {
    Tensor* t = create_zero_tensor(inp->data->shape, inp->data->ndim);
    for (int i = 0; i < inp->data->size; i++) {
        t->data->values[i] = (inp->data->values[i] > 0) ? inp->data->values[i] : 0;
    }
    t->op = RELU;
    t->num_prevs = 1;
    t->prevs[0] = inp;
    return t;
}
```

**理解**：
- `ReLU(x) = max(x, 0)`
- 如果 `x > 0`，输出 `x`；否则输出 `0`
- 保持shape不变

### Backward实现

```c
void relu_backward(Tensor* out) {
    for (int i = 0; i < out->data->size; i++) {
        out->prevs[0]->grad->values[i] = (out->prevs[0]->data->values[i] > 0) ? out->grad->values[i] : 0;
    }
}
```

**数学推导**：
- 如果 `y = ReLU(x) = max(x, 0)`，那么：
  - `∂y/∂x = 1`（当 `x > 0`）
  - `∂y/∂x = 0`（当 `x <= 0`）
- 根据链式法则：
  - `∂L/∂x = (∂L/∂y) * (∂y/∂x)`
  - 如果 `x > 0`：`∂L/∂x = ∂L/∂y`
  - 如果 `x <= 0`：`∂L/∂x = 0`

**理解**：梯度只在 `x > 0` 时传播，否则为0。

**注意**：这里使用 `=` 而不是 `+=`，因为ReLU是逐元素的，每个输入只对应一个输出。

## 4. matmul（矩阵乘法）

### Forward实现

```c
Tensor* matmul(Tensor* a, Tensor* b) {
    // (P,Q) x (Q,R) = (P,R)
    int P = a->data->shape[0];
    int Q = a->data->shape[1];
    int R = b->data->shape[1];
    Tensor* t = create_zero_tensor((int[]) {P, R}, 2);
    #pragma omp parallel for
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < R; j++) {
            float tmp = 0.0f;
            for (int k = 0; k < Q; k++) {
                int pos_a = i * a->data->strides[0] + k * a->data->strides[1];
                int pos_b = k * b->data->strides[0] + j * b->data->strides[1];
                tmp += a->data->values[pos_a] * b->data->values[pos_b];
            }
            int pos_c = i * R + j;
            t->data->values[pos_c] = tmp;
        }
    }
    t->op = MATMUL;
    t->num_prevs = 2;
    t->prevs[0] = a;
    t->prevs[1] = b;
    return t;
}
```

**理解**：
- 矩阵乘法：`C = A × B`，其中 `A` 是 `(P,Q)`，`B` 是 `(Q,R)`，`C` 是 `(P,R)`
- `C[i,j] = sum_k(A[i,k] * B[k,j])`
- 使用strides访问多维数组元素
- 使用OpenMP并行化外层循环

**Strides的使用**：
- `pos_a = i * strides[0] + k * strides[1]`：访问 `A[i,k]`
- `pos_b = k * strides[0] + j * strides[1]`：访问 `B[k,j]`

### Backward实现

```c
void matmul_backward(Tensor* out) {
    // a (P,Q), b (Q,R), c (P, R)
    int P = out->prevs[0]->data->shape[0];
    int Q = out->prevs[0]->data->shape[1];
    int R = out->prevs[1]->data->shape[1];
    
    // dc x b.T  (P,R) x (R,Q) => (P,Q)
    #pragma omp parallel for
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < Q; j++) {
            float tmp = 0.0f;
            for (int k = 0; k < R; k++) {
                // (k,j) in b.T is (j,k) in b
                int pos_b = j * out->prevs[1]->data->strides[0] + k * out->prevs[1]->data->strides[1]; 
                tmp += out->grad->values[i * R + k] * out->prevs[1]->data->values[pos_b];
            }
            int pos_da = i * Q + j;
            out->prevs[0]->grad->values[pos_da] = tmp;
        }
    }
    
    // a.T x dc  (Q,P) x (P,R) => (Q,R)
    #pragma omp parallel for
    for (int i = 0; i < Q; i++) {
        for (int j = 0; j < R; j++) {
            float tmp = 0.0f;
            for (int k = 0; k < P; k++) {
                // (i,k) in a.T is (k,i) in a
                int pos_a = k * out->prevs[0]->data->strides[0] + i * out->prevs[0]->data->strides[1]; 
                tmp += out->grad->values[k * R + j] * out->prevs[0]->data->values[pos_a];
            }
            int pos_db = i * R + j;
            out->prevs[1]->grad->values[pos_db] = tmp;
        }
    }   
}
```

**数学推导**：
- 如果 `C = A × B`，那么：
  - `∂L/∂A = (∂L/∂C) × B^T`
  - `∂L/∂B = A^T × (∂L/∂C)`

**第一部分：计算 `∂L/∂A`**
- `(∂L/∂C)` 是 `(P,R)` 矩阵
- `B^T` 是 `(R,Q)` 矩阵
- `(∂L/∂C) × B^T` 是 `(P,Q)` 矩阵
- 代码中：`tmp += out->grad->values[i * R + k] * b[j,k]`
- 这计算的是 `(∂L/∂C)[i,k] * B^T[k,j] = (∂L/∂C)[i,k] * B[j,k]`

**第二部分：计算 `∂L/∂B`**
- `A^T` 是 `(Q,P)` 矩阵
- `(∂L/∂C)` 是 `(P,R)` 矩阵
- `A^T × (∂L/∂C)` 是 `(Q,R)` 矩阵
- 代码中：`tmp += out->grad->values[k * R + j] * a[k,i]`
- 这计算的是 `A^T[i,k] * (∂L/∂C)[k,j] = A[k,i] * (∂L/∂C)[k,j]`

**理解**：矩阵乘法的梯度计算需要转置操作。

## 5. logsoftmax（对数softmax）

### Forward实现

```c
Tensor* logsoftmax(Tensor* inp) {
    // inp and out are both of shape (B,C)
    Tensor* t = create_zero_tensor(inp->data->shape, inp->data->ndim);
    for (int b = 0; b < inp->data->shape[0]; b++) {
        // 步骤1：找到最大值（数值稳定性）
        float maxv = inp->data->values[b * inp->data->strides[0]];
        for (int c = 1; c < inp->data->shape[1]; c++) {
            int pos = b * inp->data->strides[0] + c * inp->data->strides[1];
            if (maxv < inp->data->values[pos]) {
                maxv = inp->data->values[pos];
            }
        }
        // 步骤2：计算exp的和
        float sumexp = 0.0f;
        for (int c = 0; c < inp->data->shape[1]; c++) {
            int pos = b * inp->data->strides[0] + c * inp->data->strides[1];
            float expval = expf(inp->data->values[pos] - maxv);
            sumexp += expval;
        }
        // 步骤3：计算log-softmax
        for (int c = 0; c < inp->data->shape[1]; c++) {
            int pos = b * inp->data->strides[0] + c * inp->data->strides[1];
            t->data->values[pos] = inp->data->values[pos] - maxv - logf(sumexp);
        }
    }
    t->op = LOGSOFTMAX;
    t->num_prevs = 1;
    t->prevs[0] = inp;
    return t;
}
```

**理解**：
- 输入shape：`(B, C)`，其中B是batch size，C是类别数
- 对每个样本（batch）独立计算log-softmax
- **数值稳定性技巧**：先减去最大值再计算exp，避免溢出

**数学公式**：
```
log-softmax(x_i) = x_i - max(x) - log(sum(exp(x_j - max(x))))
```

**为什么减去max**：
- `exp(x)` 可能溢出（当x很大时）
- `exp(x - max)` 保证所有值 <= 1，不会溢出
- 数学上等价：`exp(x - max) / sum(exp(x_j - max)) = exp(x) / sum(exp(x_j))`

### Backward实现

```c
void logsoftmax_backward(Tensor* out) {
    // out is of shape (B,C)
    for (int b = 0; b < out->data->shape[0]; b++) {
        float gradsum = 0.0f;
        // 步骤1：计算梯度的和
        for (int c = 0; c < out->data->shape[1]; c++) {
            gradsum += out->grad->values[b * out->grad->shape[1] + c];
        }
        // 步骤2：计算每个元素的梯度
        for (int c = 0; c < out->data->shape[1]; c++) {
            int pos = b*out->data->shape[1] + c;
            out->prevs[0]->grad->values[pos] += out->grad->values[pos] - expf(out->data->values[pos]) * gradsum;
        }
    }
}
```

**数学推导**（简化版）：
- 如果 `y_i = log-softmax(x_i)`，那么：
  - `softmax(x_i) = exp(x_i) / sum(exp(x_j))`
  - `y_i = x_i - log(sum(exp(x_j)))`
- 梯度计算：
  - `∂y_i/∂x_i = 1 - softmax(x_i)`
  - `∂y_i/∂x_j = -softmax(x_j)`（当 i != j）
- 根据链式法则：
  - `∂L/∂x_i = sum_j((∂L/∂y_j) * (∂y_j/∂x_i))`
  - `= (∂L/∂y_i) - sum_j((∂L/∂y_j) * softmax(x_i))`
  - `= (∂L/∂y_i) - softmax(x_i) * sum_j(∂L/∂y_j)`

**代码对应**：
- `out->grad->values[pos]` = `∂L/∂y_i`
- `expf(out->data->values[pos])` = `softmax(x_i)`（因为 `y_i = log(softmax(x_i))`，所以 `exp(y_i) = softmax(x_i)`）
- `gradsum` = `sum_j(∂L/∂y_j)`

## 实践任务

### 任务1：为每个操作添加详细注释

在 `tensor.h` 中为每个操作添加注释，解释：
- 输入输出shape
- 数学公式
- 关键步骤

### 任务2：手动验证梯度计算

选择一个简单的计算图，手动计算梯度，然后与代码结果对比。

### 任务3：理解数值稳定性

研究logsoftmax中减去max的技巧，理解为什么能避免溢出。

## 常见问题

### Q1: 为什么matmul的backward需要转置？

**A**: 这是矩阵乘法的梯度公式决定的。`∂(AB)/∂A = (∂L/∂C) × B^T`，`∂(AB)/∂B = A^T × (∂L/∂C)`。

### Q2: 为什么logsoftmax要先减max？

**A**: 数值稳定性。`exp(x)` 在x很大时会溢出，减去max后所有值都<=0，`exp(x-max)` <= 1，不会溢出。

### Q3: relu_backward为什么用=而不是+=？

**A**: 因为relu是逐元素的，每个输入只对应一个输出，不会有梯度累加的情况。

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解每个操作的forward实现
- [ ] 理解每个操作的backward实现
- [ ] 能够推导梯度公式
- [ ] 理解数值稳定性技巧

然后可以进入阶段三：理解完整的训练流程！

