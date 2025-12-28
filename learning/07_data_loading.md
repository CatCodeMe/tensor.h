# 阶段3.2：理解数据加载和批处理

## 核心概念

### 数据格式

MNIST数据集包含：
- **训练集**：60,000个手写数字图像
- **测试集**：10,000个手写数字图像
- 每个图像：28×28像素，灰度图
- 标签：0-9的数字

### CSV格式

数据被转换为CSV格式，每行包含：
- 前784列：图像的像素值（28×28=784）
- 后10列：标签的one-hot编码

**示例**：
```
0.0,0.0,...,0.5,0.8,...,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0
```
- 前784个值：图像像素
- 后10个值：`[0,0,0,0,0,0,0,0,0,1]` 表示数字9

## 数据加载实现

### load_csv函数

```c
void load_csv(Tensor* x, Tensor* y, char* filename) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        perror("Unable to open file");
        exit(1);
    }

    char line[10000];
    char *token;
    
    for(int b = 0; b < 60000; b++) {
        if(fgets(line, sizeof(line), file) != NULL) {
            token = strtok(line, ",");
            for(int i = 0; i < 28*28 + 10; i++) {
                if (token == NULL) {
                    fprintf(stderr, "CSV format error\n");
                    exit(1);
                }
                if(i < 28*28) {
                    // 前784列是图像数据
                    x->data->values[b * 28 * 28 + i] = atof(token);
                } else {
                    // 后10列是标签（注意乘以-1）
                    y->data->values[b * 10 + (i - 28*28)] = atof(token) * (-1.0f);
                }
                token = strtok(NULL, ",");
            }
        }
    }
    fclose(file);
}
```

**理解**：
1. 打开CSV文件
2. 逐行读取
3. 用逗号分割每行
4. 前784个值存入 `x`（图像）
5. 后10个值存入 `y`（标签，注意乘以-1）

**为什么标签乘以-1**：
- 在损失函数中，`loss = mean(mul(lout, batch_y))`
- `lout` 是log-softmax输出（负数）
- `batch_y` 是one-hot编码（0或1）
- 乘以-1后，正确类别的损失是 `-log(prob)`，这是标准的负对数似然损失

### One-Hot编码

**定义**：将类别标签转换为向量表示

**示例**：
```
数字0 → [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
数字1 → [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
数字5 → [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
数字9 → [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
```

**为什么使用One-Hot**：
- 适合多分类问题
- 与softmax输出格式匹配
- 便于计算损失

## 批处理实现

### get_random_batch函数

```c
void get_random_batch(Tensor* batch_x, Tensor* batch_y, Tensor* x, Tensor* y, int B) {
    static int seeded = 0;
    if (!seeded) {
        srand(0);  // 设置随机种子
        seeded = 1;
    }
    
    if (B > x->data->shape[0] || B > y->data->shape[0]) {
        return;  // batch size太大
    }
    
    int *used_indices = (int *)calloc(x->data->shape[0], sizeof(int));
    
    for(int i = 0; i < B; i++) {
        int index;
        do {
            index = rand() % x->data->shape[0];  // 随机选择索引
        } while(used_indices[index]);  // 确保不重复
        used_indices[index] = 1;  // 标记为已使用

        // 复制图像数据
        for(int j = 0; j < 784; j++) {
            int x_index = index * x->data->strides[0] + j;
            int batch_x_index = i * batch_x->data->strides[0] + j;
            batch_x->data->values[batch_x_index] = x->data->values[x_index];
        }

        // 复制标签数据
        for(int k = 0; k < 10; k++) {
            int y_index = index * y->data->strides[0] + k * y->data->strides[1];
            int batch_y_index = i * batch_y->data->strides[0] + k * batch_y->data->strides[1];
            batch_y->data->values[batch_y_index] = y->data->values[y_index];
        }
    }
    
    free(used_indices);
}
```

**理解**：
1. **随机选择**：从60000个样本中随机选择B个（不重复）
2. **使用标记数组**：确保每个样本只被选择一次
3. **数据复制**：将选中的样本复制到batch tensor中
4. **使用strides**：正确访问多维数组

**关键点**：
- `used_indices`：标记哪些样本已被选择
- `do-while`循环：确保选择的索引不重复
- 使用strides访问多维数组元素

### 为什么需要批处理？

**优点**：
1. **效率**：批量计算比逐个计算快
2. **稳定性**：批量梯度比单个样本梯度更稳定
3. **内存**：不需要一次性加载所有数据

**缺点**：
1. **内存占用**：需要存储batch数据
2. **近似**：批量梯度是真实梯度的近似

## 数据预处理

### 像素归一化

在 `create_mnist_csv.py` 中：

```python
transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,))
])
```

**理解**：
- `ToTensor()`：将图像转换为tensor，并除以255（0-1范围）
- `Normalize((0.5,), (0.5,))`：进一步归一化到-1到1范围
  - 公式：`(x - 0.5) / 0.5 = 2x - 1`

**为什么归一化**：
- 加速训练收敛
- 避免数值问题
- 使不同特征在同一尺度

## 实践任务

### 任务1：理解CSV格式

1. 打开 `mnist_train.csv`，查看前几行
2. 理解每行的格式
3. 手动解析一行，验证理解

### 任务2：实现数据可视化

编写代码，将CSV中的一行图像数据可视化：
```c
// 伪代码
for (int i = 0; i < 28; i++) {
    for (int j = 0; j < 28; j++) {
        float pixel = x->data->values[sample_idx * 784 + i * 28 + j];
        printf("%c", pixel > 0.5 ? '#' : ' ');
    }
    printf("\n");
}
```

### 任务3：理解批处理

1. 跟踪 `get_random_batch` 的执行
2. 验证选中的样本不重复
3. 验证数据正确复制到batch tensor

### 任务4：修改批处理策略

尝试不同的批处理策略：
- 顺序采样（不随机）
- 有放回随机采样（允许重复）
- 观察对训练的影响

## 常见问题

### Q1: 为什么标签要乘以-1？

**A**: 这是为了匹配损失函数的计算方式。在 `loss = mean(mul(lout, batch_y))` 中，`lout` 是负数（log概率），`batch_y` 是0或1。乘以-1后，正确类别的损失是 `-log(prob)`，这是标准的负对数似然损失。

### Q2: 为什么使用不重复采样？

**A**: 
- 保证每个epoch中每个样本都被使用一次
- 避免某些样本被过度使用
- 更接近真实的数据分布

### Q3: 如何选择batch size？

**A**: 
- 根据GPU/CPU内存选择
- 通常选择2的幂次（32, 64, 128等）
- 可以通过实验找到最佳值
- 太小：训练不稳定
- 太大：内存占用大，可能过拟合

### Q4: 数据加载的性能如何优化？

**A**: 
- 使用多线程加载
- 预加载数据到内存
- 使用内存映射文件
- 使用更高效的数据格式（如HDF5）

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解CSV数据格式
- [ ] 理解数据加载过程
- [ ] 理解批处理的作用
- [ ] 理解One-Hot编码
- [ ] 能够修改数据加载代码

现在你已经掌握了训练流程的完整理解，可以进入阶段四：深入理解代码实现细节！

