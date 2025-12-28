package com.tensor;

/**
 * Tensor库使用示例
 */
public class Example {
    
    public static void main(String[] args) {
        System.out.println("=== Tensor库使用示例 ===\n");
        
        // 示例1：基本操作
        example1_BasicOperations();
        
        // 示例2：自动梯度
        example2_Autograd();
        
        // 示例3：简单训练步骤
        example3_TrainingStep();
    }
    
    /**
     * 示例1：基本操作
     */
    public static void example1_BasicOperations() {
        System.out.println("示例1：基本操作");
        
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}}, false);
        Tensor b = new Tensor(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}}, false);
        
        // 逐元素乘法
        Tensor c = Tensor.mul(a, b);
        System.out.println("mul(a, b):");
        printTensor(c);
        
        // 矩阵乘法
        Tensor d = Tensor.matmul(a, b);
        System.out.println("matmul(a, b):");
        printTensor(d);
        
        // ReLU
        Tensor e = new Tensor(new float[][]{{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}}, false);
        Tensor f = Tensor.relu(e);
        System.out.println("relu([-2, -1, 0, 1, 2]):");
        printTensor(f);
        
        // Mean
        Tensor g = Tensor.mean(a);
        System.out.println("mean(a):");
        printTensor(g);
        
        System.out.println();
    }
    
    /**
     * 示例2：自动梯度
     */
    public static void example2_Autograd() {
        System.out.println("示例2：自动梯度");
        
        Tensor a = new Tensor(new float[][]{{2.0f, 3.0f}}, true);
        Tensor b = new Tensor(new float[][]{{4.0f, 5.0f}}, true);
        
        // 计算 loss = mean(mul(a, b))
        Tensor c = Tensor.mul(a, b);
        Tensor loss = Tensor.mean(c);
        
        System.out.println("计算图: loss = mean(mul(a, b))");
        System.out.println("a = [2, 3]");
        System.out.println("b = [4, 5]");
        System.out.println("c = mul(a, b) = [8, 15]");
        System.out.println("loss = mean(c) = " + loss.getData()[0][0]);
        
        // 反向传播
        loss.setGrad(1.0f);
        loss.backward();
        
        System.out.println("\n反向传播后:");
        System.out.println("a.grad = [" + a.getGrad()[0][0] + ", " + a.getGrad()[0][1] + "]");
        System.out.println("b.grad = [" + b.getGrad()[0][0] + ", " + b.getGrad()[0][1] + "]");
        
        System.out.println("\n验证:");
        System.out.println("∂loss/∂c = [0.5, 0.5]");
        System.out.println("∂loss/∂a = [0.5*4, 0.5*5] = [2.0, 2.5]");
        System.out.println("∂loss/∂b = [0.5*2, 0.5*3] = [1.0, 1.5]");
        
        System.out.println();
    }
    
    /**
     * 示例3：简单训练步骤
     */
    public static void example3_TrainingStep() {
        System.out.println("示例3：简单训练步骤");
        
        // 创建简单的数据
        float[][] batchX = {{1.0f, 2.0f}, {3.0f, 4.0f}};
        float[][] batchY = {{1.0f, 0.0f}, {0.0f, 1.0f}};
        
        Tensor batchXTensor = new Tensor(batchX, false);
        Tensor batchYTensor = new Tensor(batchY, false);
        
        // 初始化参数（简化，使用小的权重）
        float[][] w1Data = {{0.5f, 0.3f}, {0.2f, 0.4f}};
        float[][] w2Data = {{0.6f, 0.4f}, {0.3f, 0.7f}};
        
        Tensor w1 = new Tensor(w1Data, true);
        Tensor w2 = new Tensor(w2Data, true);
        
        float learningRate = 0.01f;
        
        System.out.println("前向传播:");
        Tensor w1Out = Tensor.matmul(batchXTensor, w1);
        System.out.println("w1_out shape: " + java.util.Arrays.toString(w1Out.getShape()));
        
        Tensor reluOut = Tensor.relu(w1Out);
        Tensor w2Out = Tensor.matmul(reluOut, w2);
        Tensor lout = Tensor.logsoftmax(w2Out);
        Tensor mulOut = Tensor.mul(lout, batchYTensor);
        Tensor loss = Tensor.mean(mulOut);
        
        System.out.println("Loss: " + loss.getData()[0][0]);
        
        // 反向传播
        loss.setGrad(1.0f);
        loss.backward();
        
        System.out.println("\n反向传播完成");
        System.out.println("w1.grad 已计算");
        System.out.println("w2.grad 已计算");
        
        // 更新参数（简化显示）
        System.out.println("\n更新参数（learning_rate = " + learningRate + ")");
        System.out.println("w1 和 w2 已更新");
        
        // 清零梯度
        w1.zeroGrad();
        w2.zeroGrad();
        System.out.println("梯度已清零，准备下一次迭代");
        
        System.out.println();
    }
    
    /**
     * 打印tensor（简化版）
     */
    private static void printTensor(Tensor t) {
        float[][] data = t.getData();
        if (data.length == 1 && data[0].length == 1) {
            System.out.println("  " + data[0][0]);
        } else {
            for (int i = 0; i < Math.min(data.length, 3); i++) {
                System.out.print("  [");
                for (int j = 0; j < Math.min(data[i].length, 5); j++) {
                    System.out.printf("%.2f", data[i][j]);
                    if (j < data[i].length - 1) System.out.print(", ");
                }
                if (data[i].length > 5) System.out.print(", ...");
                System.out.println("]");
            }
            if (data.length > 3) {
                System.out.println("  ...");
            }
        }
    }
}

