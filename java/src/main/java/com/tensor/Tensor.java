package com.tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Tensor类：带自动梯度的多维数组
 * 
 * 这是C语言tensor库的Java实现，完全手写，不依赖第三方库（除了测试）
 */
public class Tensor {
    /**
     * 操作类型枚举
     */
    public enum OpType {
        MATMUL,    // 矩阵乘法
        MEAN,      // 平均值
        MUL,       // 逐元素乘法
        RELU,      // ReLU激活函数
        LOGSOFTMAX // 对数softmax
    }
    
    // 数据：存储前向传播的值
    private float[][] data;
    private int[] shape;
    private int size;
    private int ndim;
    
    // 梯度：存储反向传播的值
    private float[][] grad;
    
    // 计算图相关
    private OpType op;
    private List<Tensor> prevs;
    private List<Object> args;
    
    // 是否需要梯度
    private boolean requiresGrad;
    
    /**
     * 构造函数：从二维数组创建Tensor
     * 
     * @param data 二维数组数据
     * @param requiresGrad 是否需要梯度
     */
    public Tensor(float[][] data, boolean requiresGrad) {
        this.data = deepCopy(data);
        this.shape = calculateShape(data);
        this.ndim = shape.length;
        this.size = calculateSize(shape);
        this.requiresGrad = requiresGrad;
        this.grad = requiresGrad ? createZeros(shape) : null;
        this.op = null;
        this.prevs = new ArrayList<>();
        this.args = new ArrayList<>();
    }
    
    /**
     * 构造函数：从一维数组创建Tensor（自动reshape）
     */
    public Tensor(float[] data, int[] shape, boolean requiresGrad) {
        this.data = reshape1DTo2D(data, shape);
        this.shape = shape.clone();
        this.ndim = shape.length;
        this.size = calculateSize(shape);
        this.requiresGrad = requiresGrad;
        this.grad = requiresGrad ? createZeros(shape) : null;
        this.op = null;
        this.prevs = new ArrayList<>();
        this.args = new ArrayList<>();
    }
    
    /**
     * 创建零Tensor
     */
    public static Tensor zeros(int[] shape, boolean requiresGrad) {
        float[][] data = createZeros(shape);
        return new Tensor(data, requiresGrad);
    }
    
    /**
     * 创建单位Tensor（用于测试）
     */
    public static Tensor ones(int[] shape, boolean requiresGrad) {
        float[][] data = createOnes(shape);
        return new Tensor(data, requiresGrad);
    }
    
    // ========== Getters ==========
    
    public float[][] getData() {
        return data;
    }
    
    public int[] getShape() {
        return shape.clone();
    }
    
    public int getSize() {
        return size;
    }
    
    public int getNdim() {
        return ndim;
    }
    
    public float[][] getGrad() {
        return grad;
    }
    
    public boolean requiresGrad() {
        return requiresGrad;
    }
    
    // ========== Forward操作 ==========
    
    /**
     * 逐元素乘法
     */
    public static Tensor mul(Tensor a, Tensor b) {
        float[][] result = elementWiseMultiply(a.data, b.data, a.shape);
        Tensor t = new Tensor(result, a.requiresGrad || b.requiresGrad);
        t.op = OpType.MUL;
        t.prevs.add(a);
        t.prevs.add(b);
        return t;
    }
    
    /**
     * 计算平均值
     */
    public static Tensor mean(Tensor t) {
        float sum = 0.0f;
        for (int i = 0; i < t.data.length; i++) {
            for (int j = 0; j < t.data[i].length; j++) {
                sum += t.data[i][j];
            }
        }
        float[][] result = {{sum / t.size}};
        Tensor m = new Tensor(result, t.requiresGrad);
        m.op = OpType.MEAN;
        m.prevs.add(t);
        return m;
    }
    
    /**
     * 矩阵乘法
     * 注意：这里简化实现，假设输入是2D数组
     */
    public static Tensor matmul(Tensor a, Tensor b) {
        float[][] result = matrixMultiply(a.data, b.data);
        Tensor t = new Tensor(result, a.requiresGrad || b.requiresGrad);
        t.op = OpType.MATMUL;
        t.prevs.add(a);
        t.prevs.add(b);
        return t;
    }
    
    /**
     * ReLU激活函数
     */
    public static Tensor relu(Tensor t) {
        float[][] result = new float[t.data.length][];
        for (int i = 0; i < t.data.length; i++) {
            result[i] = new float[t.data[i].length];
            for (int j = 0; j < t.data[i].length; j++) {
                result[i][j] = Math.max(0, t.data[i][j]);
            }
        }
        Tensor reluTensor = new Tensor(result, t.requiresGrad);
        reluTensor.op = OpType.RELU;
        reluTensor.prevs.add(t);
        return reluTensor;
    }
    
    /**
     * 对数softmax
     * 输入shape: (B, C)，其中B是batch size，C是类别数
     */
    public static Tensor logsoftmax(Tensor t) {
        float[][] result = new float[t.data.length][];
        
        for (int b = 0; b < t.data.length; b++) {
            // 找到最大值（数值稳定性）
            float maxVal = t.data[b][0];
            for (int c = 1; c < t.data[b].length; c++) {
                if (t.data[b][c] > maxVal) {
                    maxVal = t.data[b][c];
                }
            }
            
            // 计算exp的和
            float sumExp = 0.0f;
            for (int c = 0; c < t.data[b].length; c++) {
                sumExp += Math.exp(t.data[b][c] - maxVal);
            }
            
            // 计算log-softmax
            result[b] = new float[t.data[b].length];
            float logSum = (float) Math.log(sumExp);
            for (int c = 0; c < t.data[b].length; c++) {
                result[b][c] = t.data[b][c] - maxVal - logSum;
            }
        }
        
        Tensor logsoftmaxTensor = new Tensor(result, t.requiresGrad);
        logsoftmaxTensor.op = OpType.LOGSOFTMAX;
        logsoftmaxTensor.prevs.add(t);
        return logsoftmaxTensor;
    }
    
    // ========== Backward操作 ==========
    
    /**
     * 反向传播
     * 注意：需要先设置loss的grad为1.0
     */
    public void backward() {
        if (!requiresGrad) {
            return;
        }
        
        // 调用对应操作的backward函数（只有非叶子节点才有op）
        if (op != null) {
            switch (op) {
                case MUL:
                    mulBackward();
                    break;
                case MEAN:
                    meanBackward();
                    break;
                case MATMUL:
                    matmulBackward();
                    break;
                case RELU:
                    reluBackward();
                    break;
                case LOGSOFTMAX:
                    logsoftmaxBackward();
                    break;
            }
        }
        
        // 递归处理前驱节点
        for (Tensor prev : prevs) {
            if (prev.requiresGrad) {
                prev.backward();
            }
        }
    }
    
    private void mulBackward() {
        if (prevs.size() != 2) return;
        Tensor a = prevs.get(0);
        Tensor b = prevs.get(1);
        
        if (a.requiresGrad) {
            for (int i = 0; i < grad.length; i++) {
                for (int j = 0; j < grad[i].length; j++) {
                    a.grad[i][j] += grad[i][j] * b.data[i][j];
                }
            }
        }
        
        if (b.requiresGrad) {
            for (int i = 0; i < grad.length; i++) {
                for (int j = 0; j < grad[i].length; j++) {
                    b.grad[i][j] += grad[i][j] * a.data[i][j];
                }
            }
        }
    }
    
    private void meanBackward() {
        if (prevs.size() != 1) return;
        Tensor prev = prevs.get(0);
        
        if (prev.requiresGrad) {
            float gradValue = grad[0][0] / prev.size;
            for (int i = 0; i < prev.grad.length; i++) {
                for (int j = 0; j < prev.grad[i].length; j++) {
                    prev.grad[i][j] += gradValue;
                }
            }
        }
    }
    
    private void matmulBackward() {
        if (prevs.size() != 2) return;
        Tensor a = prevs.get(0);
        Tensor b = prevs.get(1);
        
        // ∂L/∂A = (∂L/∂C) × B^T
        if (a.requiresGrad) {
            float[][] bTranspose = transpose(b.data);
            float[][] da = matrixMultiply(grad, bTranspose);
            addGrad(a.grad, da);
        }
        
        // ∂L/∂B = A^T × (∂L/∂C)
        if (b.requiresGrad) {
            float[][] aTranspose = transpose(a.data);
            float[][] db = matrixMultiply(aTranspose, grad);
            addGrad(b.grad, db);
        }
    }
    
    private void reluBackward() {
        if (prevs.size() != 1) return;
        Tensor prev = prevs.get(0);
        
        if (prev.requiresGrad) {
            for (int i = 0; i < grad.length; i++) {
                for (int j = 0; j < grad[i].length; j++) {
                    if (prev.data[i][j] > 0) {
                        prev.grad[i][j] += grad[i][j];
                    }
                }
            }
        }
    }
    
    private void logsoftmaxBackward() {
        if (prevs.size() != 1) return;
        Tensor prev = prevs.get(0);
        
        if (prev.requiresGrad) {
            for (int b = 0; b < grad.length; b++) {
                // 计算梯度的和
                float gradSum = 0.0f;
                for (int c = 0; c < grad[b].length; c++) {
                    gradSum += grad[b][c];
                }
                
                // 计算softmax
                float[] softmax = new float[data[b].length];
                for (int c = 0; c < data[b].length; c++) {
                    softmax[c] = (float) Math.exp(data[b][c]);
                }
                
                // 梯度 = 输出梯度 - softmax * 梯度之和
                for (int c = 0; c < grad[b].length; c++) {
                    prev.grad[b][c] += grad[b][c] - softmax[c] * gradSum;
                }
            }
        }
    }
    
    /**
     * 设置梯度（用于loss节点）
     */
    public void setGrad(float value) {
        if (grad != null) {
            for (int i = 0; i < grad.length; i++) {
                Arrays.fill(grad[i], value);
            }
        }
    }
    
    /**
     * 清零梯度
     */
    public void zeroGrad() {
        if (grad != null) {
            for (int i = 0; i < grad.length; i++) {
                Arrays.fill(grad[i], 0.0f);
            }
        }
    }
    
    // ========== 工具方法 ==========
    
    private static float[][] deepCopy(float[][] original) {
        float[][] copy = new float[original.length][];
        for (int i = 0; i < original.length; i++) {
            copy[i] = original[i].clone();
        }
        return copy;
    }
    
    private static int[] calculateShape(float[][] data) {
        if (data.length == 0) {
            return new int[]{0};
        }
        return new int[]{data.length, data[0].length};
    }
    
    private static int calculateSize(int[] shape) {
        int size = 1;
        for (int s : shape) {
            size *= s;
        }
        return size;
    }
    
    private static float[][] createZeros(int[] shape) {
        if (shape.length == 1) {
            return new float[][]{new float[shape[0]]};
        }
        float[][] result = new float[shape[0]][];
        for (int i = 0; i < shape[0]; i++) {
            result[i] = new float[shape[1]];
        }
        return result;
    }
    
    private static float[][] createOnes(int[] shape) {
        float[][] result = createZeros(shape);
        for (int i = 0; i < result.length; i++) {
            Arrays.fill(result[i], 1.0f);
        }
        return result;
    }
    
    private static float[][] reshape1DTo2D(float[] data, int[] shape) {
        if (shape.length == 1) {
            return new float[][]{data.clone()};
        }
        float[][] result = new float[shape[0]][shape[1]];
        for (int i = 0; i < shape[0]; i++) {
            System.arraycopy(data, i * shape[1], result[i], 0, shape[1]);
        }
        return result;
    }
    
    private static float[][] elementWiseMultiply(float[][] a, float[][] b, int[] shape) {
        float[][] result = new float[shape[0]][shape[1]];
        for (int i = 0; i < shape[0]; i++) {
            for (int j = 0; j < shape[1]; j++) {
                result[i][j] = a[i][j] * b[i][j];
            }
        }
        return result;
    }
    
    private static float[][] matrixMultiply(float[][] a, float[][] b) {
        int rowsA = a.length;
        int colsA = a[0].length;
        int colsB = b[0].length;
        
        float[][] result = new float[rowsA][colsB];
        for (int i = 0; i < rowsA; i++) {
            for (int j = 0; j < colsB; j++) {
                float sum = 0.0f;
                for (int k = 0; k < colsA; k++) {
                    sum += a[i][k] * b[k][j];
                }
                result[i][j] = sum;
            }
        }
        return result;
    }
    
    private static float[][] transpose(float[][] matrix) {
        int rows = matrix.length;
        int cols = matrix[0].length;
        float[][] result = new float[cols][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result[j][i] = matrix[i][j];
            }
        }
        return result;
    }
    
    private static void addGrad(float[][] target, float[][] source) {
        for (int i = 0; i < target.length; i++) {
            for (int j = 0; j < target[i].length; j++) {
                target[i][j] += source[i][j];
            }
        }
    }
    
    @Override
    public String toString() {
        return String.format("Tensor(shape=%s, requiresGrad=%s)", 
                Arrays.toString(shape), requiresGrad);
    }
}

