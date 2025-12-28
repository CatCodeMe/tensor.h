package com.tensor;

import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.runner.Runner;
import org.openjdk.jmh.runner.RunnerException;
import org.openjdk.jmh.runner.options.Options;
import org.openjdk.jmh.runner.options.OptionsBuilder;

import java.util.Random;
import java.util.concurrent.TimeUnit;

/**
 * 性能测试基准
 * 
 * 运行方法：
 * mvn clean package
 * java -jar target/benchmarks.jar
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@State(Scope.Benchmark)
@Warmup(iterations = 3, time = 1, timeUnit = TimeUnit.SECONDS)
@Measurement(iterations = 5, time = 1, timeUnit = TimeUnit.SECONDS)
@Fork(1)
public class PerformanceTest {
    
    private Tensor a;
    private Tensor b;
    private Tensor largeA;
    private Tensor largeB;
    
    @Setup
    public void setup() {
        Random random = new Random(42);
        
        // 小矩阵 (10x10)
        float[][] smallA = new float[10][10];
        float[][] smallB = new float[10][10];
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                smallA[i][j] = random.nextFloat();
                smallB[i][j] = random.nextFloat();
            }
        }
        a = new Tensor(smallA, false);
        b = new Tensor(smallB, false);
        
        // 大矩阵 (128x784)
        float[][] largeAData = new float[128][784];
        float[][] largeBData = new float[784][128];
        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 784; j++) {
                largeAData[i][j] = random.nextFloat();
            }
        }
        for (int i = 0; i < 784; i++) {
            for (int j = 0; j < 128; j++) {
                largeBData[i][j] = random.nextFloat();
            }
        }
        largeA = new Tensor(largeAData, false);
        largeB = new Tensor(largeBData, false);
    }
    
    @Benchmark
    public Tensor benchmarkMul() {
        return Tensor.mul(a, b);
    }
    
    @Benchmark
    public Tensor benchmarkMean() {
        return Tensor.mean(a);
    }
    
    @Benchmark
    public Tensor benchmarkMatmulSmall() {
        return Tensor.matmul(a, b);
    }
    
    @Benchmark
    public Tensor benchmarkMatmulLarge() {
        return Tensor.matmul(largeA, largeB);
    }
    
    @Benchmark
    public Tensor benchmarkRelu() {
        return Tensor.relu(a);
    }
    
    @Benchmark
    public Tensor benchmarkLogsoftmax() {
        // 创建一个 (batch_size, num_classes) 的tensor
        float[][] data = new float[128][10];
        Random random = new Random(42);
        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 10; j++) {
                data[i][j] = random.nextFloat() * 10 - 5; // -5 到 5
            }
        }
        Tensor t = new Tensor(data, false);
        return Tensor.logsoftmax(t);
    }
    
    @Benchmark
    public void benchmarkBackward() {
        Tensor a = new Tensor(new float[][]{{2.0f, 3.0f}}, true);
        Tensor b = new Tensor(new float[][]{{4.0f, 5.0f}}, true);
        Tensor c = Tensor.mul(a, b);
        Tensor loss = Tensor.mean(c);
        loss.setGrad(1.0f);
        loss.backward();
    }
    
    public static void main(String[] args) throws RunnerException {
        Options opt = new OptionsBuilder()
                .include(PerformanceTest.class.getSimpleName())
                .build();
        
        new Runner(opt).run();
    }
}

