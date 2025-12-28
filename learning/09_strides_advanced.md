# 阶段4.2：Strides的高级应用

## 核心概念

### Strides的本质

**关键理解**：Strides不仅仅是访问多维数组的工具，它还可以实现**零拷贝的数组操作**。

**核心思想**：通过改变shape和strides，可以在不复制数据的情况下"重塑"数组。

## 零拷贝操作

### 示例1：转置（Transpose）

**传统方法**（需要复制）：
```c
// 创建一个新数组，复制数据
float* transposed = malloc(rows * cols * sizeof(float));
for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
        transposed[j * rows + i] = original[i * cols + j];
    }
}
```

**使用Strides**（零拷贝）：
```c
// 只改变shape和strides，不复制数据
Arr* transpose_view(Arr* a) {
    Arr* view = malloc(sizeof(Arr));
    view->values = a->values;  // 共享数据！
    view->ndim = a->ndim;
    view->size = a->size;
    
    // 交换shape
    view->shape = malloc(2 * sizeof(int));
    view->shape[0] = a->shape[1];  // 原来是cols
    view->shape[1] = a->shape[0];  // 原来是rows
    
    // 交换strides
    view->strides = malloc(2 * sizeof(int));
    view->strides[0] = a->strides[1];  // 原来是列步长
    view->strides[1] = a->strides[0];  // 原来是行步长
    
    return view;
}
```

**理解**：
- 数据没有复制，只是改变了访问方式
- 访问 `view[i,j]` 实际上访问的是 `original[j,i]`
- 内存效率高，速度快

### 示例2：Reshape（重塑）

**传统方法**（需要复制）：
```c
// 创建一个新数组，重新排列数据
float* reshaped = malloc(new_size * sizeof(float));
// 复制和重新排列数据...
```

**使用Strides**（零拷贝，如果可能）：
```c
Arr* reshape_view(Arr* a, int* new_shape, int new_ndim) {
    // 检查是否可以零拷贝reshape
    int new_size = 1;
    for (int i = 0; i < new_ndim; i++) {
        new_size *= new_shape[i];
    }
    if (new_size != a->size) {
        return NULL;  // 不能零拷贝
    }
    
    Arr* view = malloc(sizeof(Arr));
    view->values = a->values;  // 共享数据
    view->ndim = new_ndim;
    view->size = new_size;
    view->shape = malloc(new_ndim * sizeof(int));
    memcpy(view->shape, new_shape, new_ndim * sizeof(int));
    
    // 重新计算strides
    view->strides = malloc(new_ndim * sizeof(int));
    int s = 1;
    for (int i = new_ndim - 1; i >= 0; i--) {
        view->strides[i] = s;
        s *= new_shape[i];
    }
    
    return view;
}
```

**理解**：
- 如果新shape的元素总数相同，可以零拷贝
- 只改变shape和strides，不改变数据
- 访问方式改变，但数据不变

### 示例3：切片（Slice）

**使用Strides实现切片**：
```c
Arr* slice_view(Arr* a, int start_row, int end_row, int start_col, int end_col) {
    Arr* view = malloc(sizeof(Arr));
    view->ndim = a->ndim;
    
    // 计算新的shape
    view->shape = malloc(2 * sizeof(int));
    view->shape[0] = end_row - start_row;
    view->shape[1] = end_col - start_col;
    
    // 计算新的strides（不变）
    view->strides = malloc(2 * sizeof(int));
    view->strides[0] = a->strides[0];
    view->strides[1] = a->strides[1];
    
    // 调整数据指针
    int offset = start_row * a->strides[0] + start_col * a->strides[1];
    view->values = a->values + offset;  // 指向原始数据的某个位置
    
    view->size = view->shape[0] * view->shape[1];
    
    return view;
}
```

**理解**：
- 不复制数据，只调整指针
- 通过offset指向原始数据的某个位置
- 访问 `view[i,j]` 实际上访问的是 `original[start_row+i, start_col+j]`

## 在Tensor库中的应用

### matmul中的Strides使用

查看 `matmul` 函数：

```c
int pos_a = i * a->data->strides[0] + k * a->data->strides[1];
int pos_b = k * b->data->strides[0] + j * b->data->strides[1];
```

**理解**：
- 使用strides访问多维数组元素
- 不需要知道数组的具体布局
- 支持任意形状的数组（只要维度匹配）

### matmul_backward中的转置

查看 `matmul_backward` 函数：

```c
// 计算 a 的梯度：dc × b.T
int pos_b = j * out->prevs[1]->data->strides[0] + k * out->prevs[1]->data->strides[1];
// 这实际上访问的是 b[j,k]，但在计算中作为 b.T[k,j] 使用
```

**理解**：
- 通过改变strides的使用方式，实现"逻辑转置"
- 不需要实际转置数据
- 提高效率

## 高级技巧

### 技巧1：负Strides（反向访问）

**概念**：使用负strides可以实现反向访问

**示例**：
```c
// 创建一个反向视图
Arr* reverse_view(Arr* a) {
    Arr* view = malloc(sizeof(Arr));
    view->values = a->values + (a->size - 1);  // 指向最后一个元素
    view->shape = a->shape;
    view->strides = malloc(a->ndim * sizeof(int));
    for (int i = 0; i < a->ndim; i++) {
        view->strides[i] = -a->strides[i];  // 负strides
    }
    view->ndim = a->ndim;
    view->size = a->size;
    return view;
}
```

**理解**：
- 负strides意味着向后移动
- 可以实现反向迭代
- 不需要复制数据

### 技巧2：广播（Broadcasting）

**概念**：通过调整strides，可以实现广播操作

**示例**：
```c
// 将 (10,) 数组广播到 (3, 10)
Arr* broadcast_view(Arr* a, int* target_shape) {
    Arr* view = malloc(sizeof(Arr));
    view->values = a->values;  // 共享数据
    view->ndim = 2;
    view->shape = malloc(2 * sizeof(int));
    view->shape[0] = target_shape[0];
    view->shape[1] = a->shape[0];
    
    view->strides = malloc(2 * sizeof(int));
    view->strides[0] = 0;  // 关键：第一维的stride为0
    view->strides[1] = a->strides[0];
    
    return view;
}
```

**理解**：
- stride为0意味着在某个维度上不移动
- 可以实现广播，不需要复制数据
- 访问 `view[i,j]` 实际上访问的是 `a[j]`（i被忽略）

## 实践任务

### 任务1：实现转置视图

实现一个 `transpose_view` 函数，创建转置视图而不复制数据。

### 任务2：实现Reshape视图

实现一个 `reshape_view` 函数，在可能的情况下创建reshape视图。

### 任务3：实现切片视图

实现一个 `slice_view` 函数，创建数组的切片视图。

### 任务4：理解matmul中的strides

跟踪 `matmul` 和 `matmul_backward` 中的strides使用，理解如何通过strides实现转置。

## 注意事项

### 1. 内存生命周期

**问题**：视图共享原始数据，原始数据释放后视图失效

**解决**：
- 确保原始数据在视图使用期间有效
- 或者使用引用计数
- 或者明确所有权

### 2. 写操作

**问题**：通过视图修改数据会影响原始数据

**示例**：
```c
Arr* original = create_arr(data, shape, ndim);
Arr* view = transpose_view(original);
view->values[0] = 999;  // 这也修改了original！
```

**解决**：
- 如果需要独立副本，必须复制数据
- 或者明确文档说明视图是共享的

### 3. 性能考虑

**优点**：
- 零拷贝，速度快
- 内存效率高

**缺点**：
- 可能影响缓存局部性
- 某些操作可能变慢（如转置后的访问）

## 常见问题

### Q1: 什么时候可以使用零拷贝？

**A**: 
- 当操作只改变访问方式，不改变数据时
- 当新shape的元素总数相同时（reshape）
- 当只是改变维度顺序时（transpose）

### Q2: 为什么matmul_backward中不实际转置？

**A**: 
- 转置需要复制数据，成本高
- 通过改变strides的使用方式，可以实现"逻辑转置"
- 提高效率

### Q3: Strides的局限性是什么？

**A**: 
- 不能实现所有操作（如某些reshape需要复制）
- 可能影响缓存性能
- 需要小心处理内存生命周期

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解strides的高级应用
- [ ] 理解零拷贝操作
- [ ] 能够实现转置、reshape等视图
- [ ] 理解strides在性能优化中的作用

现在你已经深入理解了tensor库的实现细节，可以进入阶段五：用其他语言重新实现这个库！

