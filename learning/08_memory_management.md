# 阶段4.1：理解内存管理

## 核心概念

### C语言中的内存管理

在C语言中，需要手动管理内存：
- **分配**：使用 `malloc`、`calloc`
- **释放**：使用 `free`
- **责任**：程序员负责确保每个分配的内存都被释放

### Tensor库中的内存结构

每个Tensor包含多个需要管理的内存块：

```c
typedef struct Tensor {
    Arr* data;      // 需要管理
    Arr* grad;     // 需要管理
    // ...
} Tensor;

typedef struct {
    float* values;  // 需要管理
    int* shape;     // 需要管理
    int* strides;   // 需要管理
    // ...
} Arr;
```

**内存层次**：
```
Tensor
  ├─ Arr* data
  │   ├─ float* values (malloc)
  │   ├─ int* shape (malloc)
  │   └─ int* strides (malloc)
  └─ Arr* grad
      ├─ float* values (malloc)
      ├─ int* shape (malloc)
      └─ int* strides (malloc)
```

## 内存分配函数

### create_arr_zeros

```c
Arr* create_arr_zeros(int* shape, int ndim) {
    Arr* arr = (Arr*) malloc(sizeof(Arr));
    if (!arr) return NULL;

    arr->ndim = ndim;
    arr->shape = (int*) malloc(ndim * sizeof(int));
    if (!arr->shape) {
        free(arr);
        return NULL;
    }
    memcpy(arr->shape, shape, ndim * sizeof(int));

    arr->strides = (int*) malloc(ndim * sizeof(int));
    if (!arr->strides) {
        free(arr->shape);
        free(arr);
        return NULL;
    }

    arr->size = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        arr->strides[i] = arr->size;
        arr->size *= shape[i];
    }

    arr->values = (float*) calloc(arr->size, sizeof(float));
    if (!arr->values) {
        free(arr->strides);
        free(arr->shape);
        free(arr);
        return NULL;
    }

    return arr;
}
```

**理解**：
1. **分配Arr结构**：`malloc(sizeof(Arr))`
2. **分配shape数组**：`malloc(ndim * sizeof(int))`
3. **分配strides数组**：`malloc(ndim * sizeof(int))`
4. **计算size和strides**
5. **分配values数组**：`calloc(size, sizeof(float))`（初始化为0）

**错误处理**：
- 每次分配后检查是否成功
- 如果失败，释放已分配的内存
- 返回NULL表示失败

**为什么使用calloc**：
- `calloc` 会将内存初始化为0
- 比 `malloc` + `memset` 更高效

### create_arr

```c
Arr* create_arr(float* data, int* shape, int ndim) {
    Arr* arr = create_arr_zeros(shape, ndim);
    memcpy(arr->values, data, arr->size * sizeof(float));
    return arr;
}
```

**理解**：
- 先创建零数组
- 然后复制数据
- 简化了代码，复用 `create_arr_zeros`

### create_tensor

```c
Tensor* create_tensor(float* data, int* shape, int ndim) {
    Arr* d = create_arr(data, shape, ndim);
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    t->data = d;
    t->grad = create_arr_zeros(shape, ndim);
    t->op = -1;
    t->num_prevs = 0;
    return t;
}
```

**理解**：
- 创建data数组（有数据）
- 创建grad数组（初始化为0）
- 设置op为-1（叶子节点）
- 设置num_prevs为0（没有前驱）

### create_zero_tensor

```c
Tensor* create_zero_tensor(int* shape, int ndim) {
    Arr* d = create_arr_zeros(shape, ndim);
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    t->data = create_arr_zeros(shape, ndim);
    t->grad = create_arr_zeros(shape, ndim);
    t->op = -1;
    t->num_prevs = 0;
    return t;
}
```

**理解**：
- 创建data数组（初始化为0）
- 创建grad数组（初始化为0）
- 用于创建参数tensor或中间结果

## 内存释放函数

### free_arr

```c
void free_arr(Arr* a) {
    if (a == NULL) return;
    if (a->values != NULL) {
        free(a->values);
    }
    if (a->shape != NULL) {
        free(a->shape);
    }
    if (a->strides != NULL) {
        free(a->strides);
    }
    free(a);
}
```

**理解**：
1. **检查NULL**：避免重复释放
2. **释放values**：`free(a->values)`
3. **释放shape**：`free(a->shape)`
4. **释放strides**：`free(a->strides)`
5. **释放Arr结构**：`free(a)`

**释放顺序**：
- 先释放内部指针
- 再释放结构本身
- 顺序很重要！

### free_tensor

```c
void free_tensor(Tensor* t) {
    if (t == NULL) return;
    if (t->data != NULL) free_arr(t->data);
    if (t->grad != NULL) free_arr(t->grad);
    free(t);
}
```

**理解**：
1. **检查NULL**
2. **释放data**：调用 `free_arr(t->data)`
3. **释放grad**：调用 `free_arr(t->grad)`
4. **释放Tensor结构**：`free(t)`

**注意**：
- 只释放Tensor本身的内存
- **不释放prevs**：因为prevs可能被其他tensor共享
- 这是设计选择：避免重复释放

## 内存管理的最佳实践

### 1. 配对原则

**规则**：每个 `malloc` 必须有对应的 `free`

**示例**：
```c
Tensor* t = create_tensor(data, shape, ndim);
// ... 使用t ...
free_tensor(t);  // 必须释放
```

### 2. 避免重复释放

**问题**：释放已经释放的内存会导致未定义行为

**解决**：
- 释放后设置为NULL
- 检查NULL再释放

**示例**：
```c
if (t != NULL) {
    free_tensor(t);
    t = NULL;  // 设置为NULL
}
```

### 3. 避免内存泄漏

**问题**：分配的内存没有释放

**常见场景**：
- 中间tensor在训练循环中创建，但忘记释放
- 错误处理路径中忘记释放

**解决**：
- 每次创建tensor后，确保有对应的释放
- 使用工具检测内存泄漏（如valgrind）

### 4. 共享内存的处理

**问题**：多个tensor可能共享同一个Arr

**示例**：
```c
Tensor* a = create_tensor(data, shape, ndim);
Tensor* b = a;  // b指向同一个tensor
free_tensor(a);
// 现在b指向已释放的内存！
```

**解决**：
- 避免直接赋值指针
- 如果需要共享，使用引用计数
- 或者明确所有权，只由一个tensor负责释放

## 训练循环中的内存管理

查看 `test.c` 中的训练循环：

```c
for (int i = 0; i < 5000; i++) {
    // 创建中间tensor
    Tensor* w1_out = matmul(batch_x, w1);
    Tensor* relu_out = relu(w1_out);
    Tensor* w2_out = matmul(relu_out, w2);
    Tensor* lout = logsoftmax(w2_out);
    Tensor* mul_out = mul(lout, batch_y);
    Tensor* loss = mean(mul_out);
    
    // ... 使用这些tensor ...
    
    // 每次迭代后释放
    free_tensor(w1_out);
    free_tensor(relu_out);
    free_tensor(w2_out);
    free_tensor(lout);
    free_tensor(mul_out);
    free_tensor(loss);
}
```

**理解**：
- 每次迭代创建6个中间tensor
- 每次迭代后释放这6个tensor
- 参数tensor（w1, w2）不释放，因为需要保留

**为什么这样设计**：
- 中间tensor只在一次迭代中使用
- 释放后可以重用内存
- 避免内存占用无限增长

## 内存泄漏检测

### 使用valgrind

```bash
valgrind --leak-check=full ./testc
```

**输出示例**：
```
==12345== HEAP SUMMARY:
==12345==     in use at exit: 0 bytes in 0 blocks
==12345==   total heap usage: 1,000 allocs, 1,000 frees, 100,000 bytes allocated
==12345==
==12345== All heap blocks were freed -- no leaks are possible
```

**如果没有泄漏**：`All heap blocks were freed`

**如果有泄漏**：会显示未释放的内存位置

### 手动计数

添加全局计数器：
```c
static int alloc_count = 0;
static int free_count = 0;

void* my_malloc(size_t size) {
    alloc_count++;
    return malloc(size);
}

void my_free(void* ptr) {
    free_count++;
    free(ptr);
}
```

在程序结束时检查：
```c
printf("Allocated: %d, Freed: %d\n", alloc_count, free_count);
```

## 实践任务

### 任务1：理解内存分配

1. 跟踪一个tensor的创建过程
2. 列出所有分配的内存块
3. 理解每个内存块的用途

### 任务2：检查内存泄漏

1. 使用valgrind运行test.c
2. 检查是否有内存泄漏
3. 如果有，修复它们

### 任务3：实现内存池

尝试实现一个简单的内存池：
- 预分配一大块内存
- 从池中分配小块内存
- 减少malloc/free的调用次数

### 任务4：理解共享内存

1. 创建一个tensor
2. 创建另一个tensor共享data
3. 理解释放时的注意事项

## 常见问题

### Q1: 为什么prevs不释放？

**A**: 
- prevs是指向其他tensor的指针
- 这些tensor可能被其他地方使用
- 释放prevs会导致其他tensor失效
- 设计选择：由创建者负责释放，prevs只是引用

### Q2: 如何避免内存泄漏？

**A**: 
1. 每个malloc都有对应的free
2. 使用工具检测（valgrind）
3. 遵循配对原则
4. 在错误处理路径中也要释放

### Q3: 为什么使用calloc而不是malloc？

**A**: 
- calloc会将内存初始化为0
- 对于grad数组，初始化为0是必要的
- 比malloc+memset更高效

### Q4: 内存分配失败怎么办？

**A**: 
- 检查返回值是否为NULL
- 释放已分配的内存
- 返回错误或退出程序
- 代码中已经有错误处理

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解内存分配和释放的过程
- [ ] 理解内存管理的责任
- [ ] 能够检测和修复内存泄漏
- [ ] 理解共享内存的处理

然后可以进入阶段4.2：理解Strides的高级应用！

