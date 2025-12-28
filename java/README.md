# Java版本的Tensor库实现

这是C语言tensor库的Java实现，完全手写，不依赖第三方库（除了测试和性能测试）。

## 项目结构

```
java/
├── pom.xml                          # Maven配置文件
├── README.md                        # 本文件
└── src/
    ├── main/
    │   └── java/
    │       └── com/
    │           └── tensor/
    │               ├── Tensor.java          # Tensor核心类
    │               └── TrainMNIST.java     # MNIST训练示例
    └── test/
        └── java/
            └── com/
                └── tensor/
                    └── TensorTest.java      # 单元测试
```

## 特性

- ✅ 完全手写实现，不依赖第三方库（除了测试）
- ✅ 支持自动梯度计算（Autograd）
- ✅ 实现所有核心操作：mul, mean, matmul, relu, logsoftmax
- ✅ 完整的反向传播实现
- ✅ MNIST训练示例
- ✅ 单元测试
- ✅ Maven项目结构，方便打包

## 编译和运行

### 编译项目

```bash
cd java
mvn clean compile
```

### 运行测试

```bash
mvn test
```

### 打包

```bash
mvn package
```

打包后会生成 `target/tensor-java-1.0.0.jar`

### 运行MNIST训练

首先需要准备MNIST数据（运行 `create_mnist_csv.py`），然后：

```bash
# 编译
mvn compile

# 运行（需要指定CSV文件路径）
java -cp target/classes com.tensor.TrainMNIST ../mnist_train.csv
```

或者使用Maven运行：

```bash
mvn exec:java -Dexec.mainClass="com.tensor.TrainMNIST" -Dexec.args="../mnist_train.csv"
```

## 使用示例

### 基本操作

```java
import com.tensor.Tensor;

// 创建tensor
Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}}, true);
Tensor b = new Tensor(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}}, true);

// 逐元素乘法
Tensor c = Tensor.mul(a, b);

// 矩阵乘法
Tensor d = Tensor.matmul(a, b);

// ReLU
Tensor e = Tensor.relu(a);
```

### 自动梯度

```java
// 创建tensor
Tensor a = new Tensor(new float[][]{{2.0f, 3.0f}}, true);
Tensor b = new Tensor(new float[][]{{4.0f, 5.0f}}, true);

// 计算 loss = mean(mul(a, b))
Tensor c = Tensor.mul(a, b);
Tensor loss = Tensor.mean(c);

// 反向传播
loss.setGrad(1.0f);
loss.backward();

// 查看梯度
float[][] aGrad = a.getGrad();
float[][] bGrad = b.getGrad();
```

### 训练循环

```java
// 初始化参数
Tensor w1 = Tensor.zeros(new int[]{784, 128}, true);
Tensor w2 = Tensor.zeros(new int[]{128, 10}, true);

// 训练循环
for (int epoch = 0; epoch < numEpochs; epoch++) {
    // 前向传播
    Tensor w1Out = Tensor.matmul(batchX, w1);
    Tensor reluOut = Tensor.relu(w1Out);
    Tensor w2Out = Tensor.matmul(reluOut, w2);
    Tensor lout = Tensor.logsoftmax(w2Out);
    Tensor mulOut = Tensor.mul(lout, batchY);
    Tensor loss = Tensor.mean(mulOut);
    
    // 反向传播
    loss.setGrad(1.0f);
    loss.backward();
    
    // 更新参数
    updateWeights(w1, learningRate);
    updateWeights(w2, learningRate);
    
    // 清零梯度
    w1.zeroGrad();
    w2.zeroGrad();
}
```

## 与C版本的对比

### 相同点

1. **核心概念**：Tensor结构、自动梯度、计算图
2. **操作实现**：所有操作的forward和backward逻辑相同
3. **训练流程**：完全相同的训练流程

### 不同点

1. **内存管理**：
   - C版本：手动管理（malloc/free）
   - Java版本：自动垃圾回收

2. **数组实现**：
   - C版本：使用1D数组+strides
   - Java版本：使用2D数组（简化实现）

3. **代码风格**：
   - C版本：过程式编程
   - Java版本：面向对象编程

## 性能优化建议

1. **使用JIT编译**：Java的JIT编译器会自动优化热点代码
2. **并行计算**：可以使用Java的并行流（ParallelStream）加速
3. **内存优化**：减少对象创建，重用数组
4. **使用原生数组**：避免使用ArrayList等集合类

## 扩展练习

1. **添加更多操作**：
   - add（加法）
   - sub（减法）
   - transpose（转置）
   - reshape（重塑）

2. **实现优化器**：
   - SGD（随机梯度下降）
   - Adam优化器
   - RMSprop优化器

3. **性能测试**：
   - 使用JMH进行性能基准测试
   - 与C版本和Python版本对比

4. **GPU加速**：
   - 使用Java的GPU库（如Aparapi）
   - 或使用JNI调用CUDA

## 注意事项

1. **数组维度**：当前实现主要支持2D数组，需要扩展以支持更高维度
2. **内存效率**：Java的2D数组可能不如C版本的1D数组+strides高效
3. **数值精度**：使用float而不是double，与C版本保持一致

## 依赖

- **编译时**：无（纯Java实现）
- **测试时**：JUnit 5
- **性能测试**：JMH（可选）

## 许可证

与原始C版本保持一致。

## 贡献

欢迎提交问题和改进建议！

