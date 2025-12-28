# 阶段3.1：理解训练循环

## 核心概念

### 训练的目标

**目标**：找到神经网络的参数（weights），使得模型能够正确预测。

**方法**：通过最小化损失函数来调整参数。

### 完整的训练流程

```
1. 数据准备
   ↓
2. 参数初始化
   ↓
3. 训练循环（重复多次）：
   a. 选择一批数据
   b. 前向传播（计算损失）
   c. 反向传播（计算梯度）
   d. 更新参数
   ↓
4. 模型训练完成
```

## 详细步骤解析

### 步骤1：数据准备

查看 `test.c` 中的数据加载：

```c
Tensor* x = create_zero_tensor((int[]){60000,784}, 2);  // 60000个样本，每个784维
Tensor* y = create_zero_tensor((int[]){60000,10}, 2);     // 60000个标签，每个10维（one-hot）

load_csv(x, y, "mnist_train.csv");
```

**理解**：
- `x`：训练图像，shape = `(60000, 784)`
  - 60000个样本
  - 每个样本是28×28=784个像素
  - 像素值已经归一化到0-1之间
- `y`：标签，shape = `(60000, 10)`
  - 60000个标签
  - 每个标签是10维的one-hot向量
  - 例如：数字5 → `[0,0,0,0,0,1,0,0,0,0]`

### 步骤2：参数初始化

```c
Tensor* w1 = create_zero_tensor((int[]){784,128}, 2);
Tensor* w2 = create_zero_tensor((int[]){128,10}, 2);

for (int i = 0; i < w1->data->size; i++) 
    w1->data->values[i] = kaiming_uniform(784);
for (int i = 0; i < w2->data->size; i++) 
    w2->data->values[i] = kaiming_uniform(128);
```

**理解**：
- `w1`：第一层权重，shape = `(784, 128)`
  - 784个输入特征 → 128个隐藏单元
- `w2`：第二层权重，shape = `(128, 10)`
  - 128个隐藏单元 → 10个输出类别

**Kaiming初始化**：
```c
float kaiming_uniform(int fan_in) {
    float gain = sqrtf(2.0f);  // ReLU的gain
    float std = gain / sqrtf(fan_in);
    float bound = sqrtf(3.0f) * std;
    return rand_range(-bound, bound);
}
```

**为什么使用Kaiming初始化**：
- 保持激活值的方差，避免梯度消失或爆炸
- 适合ReLU激活函数
- 比随机初始化效果更好

### 步骤3：训练循环

```c
int B = 128;        // batch size
float lr = 0.005;   // learning rate

for (int i = 0; i < 5000; i++) {
    // 3a. 选择一批数据
    get_random_batch(batch_x, batch_y, x, y, B);
    
    // 3b. 前向传播
    Tensor* w1_out = matmul(batch_x, w1);
    Tensor* relu_out = relu(w1_out);
    Tensor* w2_out = matmul(relu_out, w2);
    Tensor* lout = logsoftmax(w2_out);
    Tensor* mul_out = mul(lout, batch_y);
    Tensor* loss = mean(mul_out);
    
    // 3c. 反向传播
    loss->grad->values[0] = 1.0f;
    backward(loss);
    
    // 3d. 更新参数
    for (int i = 0; i < w1->data->size; i++) {
        w1->data->values[i] -= w1->grad->values[i] * lr;
        w1->grad->values[i] = 0.0f;
    }
    for (int i = 0; i < w2->data->size; i++) {
        w2->data->values[i] -= w2->grad->values[i] * lr;
        w2->grad->values[i] = 0.0f;
    }
    
    // 清理中间tensor
    free_tensor(w1_out);
    free_tensor(relu_out);
    free_tensor(w2_out);
    free_tensor(lout);
    free_tensor(mul_out);
    free_tensor(loss);
}
```

### 步骤3a：选择一批数据

```c
get_random_batch(batch_x, batch_y, x, y, B);
```

**理解**：
- 从60000个样本中随机选择128个
- `batch_x`：shape = `(128, 784)`
- `batch_y`：shape = `(128, 10)`

**为什么使用batch**：
- 提高训练效率（并行计算）
- 稳定梯度估计（比单个样本更稳定）
- 内存友好（不需要一次性加载所有数据）

### 步骤3b：前向传播

**计算图**：
```
batch_x (128, 784)
    ↓ matmul × w1
w1_out (128, 128)
    ↓ relu
relu_out (128, 128)
    ↓ matmul × w2
w2_out (128, 10)
    ↓ logsoftmax
lout (128, 10)
    ↓ mul × batch_y
mul_out (128, 10)
    ↓ mean
loss (标量)
```

**每一步的作用**：
1. `matmul(batch_x, w1)`：线性变换，提取特征
2. `relu(w1_out)`：非线性激活
3. `matmul(relu_out, w2)`：线性变换，输出类别分数
4. `logsoftmax(w2_out)`：转换为对数概率
5. `mul(lout, batch_y)`：与真实标签相乘
6. `mean(mul_out)`：计算平均损失

### 步骤3c：反向传播

```c
loss->grad->values[0] = 1.0f;  // 设置损失函数的梯度为1
backward(loss);                 // 反向传播计算所有梯度
```

**理解**：
- `loss->grad->values[0] = 1.0f`：损失函数对自身的梯度是1
- `backward(loss)`：从loss开始，递归计算所有参数的梯度
- 执行后，`w1->grad` 和 `w2->grad` 包含了损失对它们的梯度

### 步骤3d：更新参数

```c
for (int i = 0; i < w1->data->size; i++) {
    w1->data->values[i] -= w1->grad->values[i] * lr;
    w1->grad->values[i] = 0.0f;
}
```

**理解**：
- `w1->data->values[i] -= w1->grad->values[i] * lr`：梯度下降更新
- `w1->grad->values[i] = 0.0f`：清零梯度，为下次迭代准备

**梯度下降公式**：
```
w = w - learning_rate * gradient
```

**为什么清零梯度**：
- 每次迭代的梯度是独立的
- 不清零会导致梯度累加，结果错误

### 步骤4：清理内存

```c
free_tensor(w1_out);
free_tensor(relu_out);
// ...
```

**理解**：
- 中间tensor只在一次迭代中使用
- 每次迭代后释放，避免内存泄漏
- 参数tensor（w1, w2）不释放，因为需要保留

## 超参数

### Batch Size（批大小）

**定义**：每次迭代使用的样本数量

**影响**：
- 太小：训练不稳定，速度慢
- 太大：内存占用大，可能过拟合
- 常见值：32, 64, 128, 256

**本项目**：`B = 128`

### Learning Rate（学习率）

**定义**：参数更新的步长

**影响**：
- 太大：可能跳过最优解，甚至发散
- 太小：训练太慢，可能陷入局部最优
- 常见值：0.001 - 0.01

**本项目**：`lr = 0.005`

### 迭代次数

**定义**：训练循环执行的次数

**影响**：
- 太少：模型未充分训练
- 太多：可能过拟合，浪费时间

**本项目**：5000次迭代

## 训练过程观察

运行训练代码，观察输出：

```
batch: 0 loss: 0.693147
batch: 100 loss: 0.523456
batch: 200 loss: 0.412345
...
batch: 4900 loss: 0.012345
```

**理解**：
- 损失值应该逐渐下降
- 如果损失不下降，可能需要调整学习率
- 如果损失震荡，可能需要减小学习率

## 实践任务

### 任务1：运行训练代码

1. 准备MNIST数据（运行 `create_mnist_csv.py`）
2. 编译 `test.c`
3. 运行并观察损失值变化

### 任务2：调整超参数

尝试不同的超参数组合：
- batch size: 64, 128, 256
- learning rate: 0.001, 0.005, 0.01
- 迭代次数: 1000, 5000, 10000

观察对训练的影响。

### 任务3：理解每一步的作用

在代码中添加打印语句，观察：
- 每个tensor的shape
- 损失值的变化
- 梯度的值

## 常见问题

### Q1: 为什么损失值有时会上升？

**A**: 
- 学习率太大，可能跳过最优解
- 这是正常的，只要总体趋势是下降的

### Q2: 如何判断训练是否完成？

**A**: 
- 损失值不再下降
- 达到预设的迭代次数
- 验证集准确率不再提升

### Q3: 为什么需要多次迭代？

**A**: 
- 每次迭代只做微小的参数调整
- 需要多次迭代才能收敛到最优解
- 类似于爬山，每次只能走一小步

### Q4: 如何选择batch size？

**A**: 
- 根据内存大小选择
- 通常选择2的幂次（32, 64, 128等）
- 可以通过实验找到最佳值

## 下一步

完成这些任务后，你应该能够：
- [ ] 理解完整的训练流程
- [ ] 理解每个步骤的作用
- [ ] 能够调整超参数
- [ ] 能够运行训练代码

然后可以进入阶段3.2：理解数据加载和批处理！

