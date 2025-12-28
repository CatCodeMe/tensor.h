package com.tensor;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * MNIST训练示例
 * 
 * 注意：需要先运行create_mnist_csv.py生成CSV文件
 */
public class TrainMNIST {
    
    private static final int NUM_SAMPLES = 60000;
    private static final int IMAGE_SIZE = 784; // 28 * 28
    private static final int NUM_CLASSES = 10;
    private static final int BATCH_SIZE = 128;
    private static final float LEARNING_RATE = 0.005f;
    private static final int NUM_EPOCHS = 5000;
    
    /**
     * 加载CSV数据
     */
    public static void loadCSV(String filename, float[][] xData, float[][] yData) throws IOException {
        BufferedReader reader = new BufferedReader(new FileReader(filename));
        String line;
        int sampleIdx = 0;
        
        while ((line = reader.readLine()) != null && sampleIdx < NUM_SAMPLES) {
            String[] tokens = line.split(",");
            
            // 前784列是图像数据
            for (int i = 0; i < IMAGE_SIZE; i++) {
                xData[sampleIdx][i] = Float.parseFloat(tokens[i]);
            }
            
            // 后10列是标签（注意乘以-1，与C版本保持一致）
            for (int i = 0; i < NUM_CLASSES; i++) {
                yData[sampleIdx][i] = Float.parseFloat(tokens[IMAGE_SIZE + i]) * (-1.0f);
            }
            
            sampleIdx++;
        }
        
        reader.close();
    }
    
    /**
     * 随机选择一批数据
     */
    public static void getRandomBatch(float[][] xData, float[][] yData, 
                                     float[][] batchX, float[][] batchY, 
                                     Random random) {
        boolean[] used = new boolean[NUM_SAMPLES];
        
        for (int i = 0; i < BATCH_SIZE; i++) {
            int index;
            do {
                index = random.nextInt(NUM_SAMPLES);
            } while (used[index]);
            used[index] = true;
            
            // 复制数据
            System.arraycopy(xData[index], 0, batchX[i], 0, IMAGE_SIZE);
            System.arraycopy(yData[index], 0, batchY[i], 0, NUM_CLASSES);
        }
    }
    
    /**
     * Kaiming均匀初始化
     */
    public static float kaimingUniform(int fanIn) {
        float gain = (float) Math.sqrt(2.0);
        float std = gain / (float) Math.sqrt(fanIn);
        float bound = (float) Math.sqrt(3.0) * std;
        Random random = new Random();
        return random.nextFloat() * 2 * bound - bound;
    }
    
    /**
     * 初始化权重
     */
    public static Tensor initializeWeights(int[] shape, int fanIn) {
        float[][] weights = new float[shape[0]][shape[1]];
        for (int i = 0; i < shape[0]; i++) {
            for (int j = 0; j < shape[1]; j++) {
                weights[i][j] = kaimingUniform(fanIn);
            }
        }
        return new Tensor(weights, true);
    }
    
    /**
     * 训练函数
     */
    public static void train(String csvFile) throws IOException {
        System.out.println("加载MNIST数据...");
        
        // 分配内存
        float[][] xData = new float[NUM_SAMPLES][IMAGE_SIZE];
        float[][] yData = new float[NUM_SAMPLES][NUM_CLASSES];
        
        // 加载数据
        loadCSV(csvFile, xData, yData);
        System.out.println("数据加载完成");
        
        // 初始化参数
        System.out.println("初始化参数...");
        Tensor w1 = initializeWeights(new int[]{IMAGE_SIZE, 128}, IMAGE_SIZE);
        Tensor w2 = initializeWeights(new int[]{128, NUM_CLASSES}, 128);
        
        // 批数据
        float[][] batchX = new float[BATCH_SIZE][IMAGE_SIZE];
        float[][] batchY = new float[BATCH_SIZE][NUM_CLASSES];
        
        Random random = new Random(0); // 固定随机种子
        
        System.out.println("开始训练...");
        System.out.printf("Batch size: %d, Learning rate: %f, Epochs: %d%n", 
                         BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS);
        
        long startTime = System.currentTimeMillis();
        
        for (int epoch = 0; epoch < NUM_EPOCHS; epoch++) {
            // 选择一批数据
            getRandomBatch(xData, yData, batchX, batchY, random);
            
            // 创建tensor
            Tensor batchXTensor = new Tensor(batchX, false);
            Tensor batchYTensor = new Tensor(batchY, false);
            
            // 前向传播
            Tensor w1Out = Tensor.matmul(batchXTensor, w1);
            Tensor reluOut = Tensor.relu(w1Out);
            Tensor w2Out = Tensor.matmul(reluOut, w2);
            Tensor lout = Tensor.logsoftmax(w2Out);
            Tensor mulOut = Tensor.mul(lout, batchYTensor);
            Tensor loss = Tensor.mean(mulOut);
            
            // 反向传播
            loss.setGrad(1.0f);
            loss.backward();
            
            // 打印损失
            if (epoch % 100 == 0) {
                float lossValue = loss.getData()[0][0];
                System.out.printf("Epoch %d: loss = %.6f%n", epoch, lossValue);
            }
            
            // 更新参数
            updateWeights(w1, LEARNING_RATE);
            updateWeights(w2, LEARNING_RATE);
            
            // 清零梯度
            w1.zeroGrad();
            w2.zeroGrad();
        }
        
        long endTime = System.currentTimeMillis();
        double elapsedTime = (endTime - startTime) / 1000.0;
        
        System.out.println("训练完成！");
        System.out.printf("总耗时: %.2f 秒%n", elapsedTime);
    }
    
    /**
     * 更新权重
     */
    private static void updateWeights(Tensor w, float lr) {
        float[][] grad = w.getGrad();
        float[][] data = w.getData();
        
        for (int i = 0; i < data.length; i++) {
            for (int j = 0; j < data[i].length; j++) {
                data[i][j] -= grad[i][j] * lr;
            }
        }
    }
    
    public static void main(String[] args) {
        if (args.length < 1) {
            System.out.println("用法: java TrainMNIST <csv_file>");
            System.out.println("例如: java TrainMNIST ../mnist_train.csv");
            return;
        }
        
        try {
            train(args[0]);
        } catch (IOException e) {
            System.err.println("错误: " + e.getMessage());
            e.printStackTrace();
        }
    }
}

