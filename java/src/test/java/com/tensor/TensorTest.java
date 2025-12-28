package com.tensor;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Tensor类的单元测试
 */
public class TensorTest {
    
    @Test
    public void testBasicOperations() {
        // 测试基本操作
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}}, true);
        Tensor b = new Tensor(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}}, true);
        
        // 测试mul
        Tensor c = Tensor.mul(a, b);
        assertEquals(5.0f, c.getData()[0][0], 1e-6);
        assertEquals(12.0f, c.getData()[0][1], 1e-6);
        assertEquals(21.0f, c.getData()[1][0], 1e-6);
        assertEquals(32.0f, c.getData()[1][1], 1e-6);
    }
    
    @Test
    public void testMean() {
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}}, true);
        Tensor m = Tensor.mean(a);
        assertEquals(2.5f, m.getData()[0][0], 1e-6);
    }
    
    @Test
    public void testMatmul() {
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}}, true);
        Tensor b = new Tensor(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}}, true);
        
        Tensor c = Tensor.matmul(a, b);
        assertEquals(19.0f, c.getData()[0][0], 1e-6);
        assertEquals(22.0f, c.getData()[0][1], 1e-6);
        assertEquals(43.0f, c.getData()[1][0], 1e-6);
        assertEquals(50.0f, c.getData()[1][1], 1e-6);
    }
    
    @Test
    public void testRelu() {
        Tensor a = new Tensor(new float[][]{{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}}, true);
        Tensor b = Tensor.relu(a);
        
        assertEquals(0.0f, b.getData()[0][0], 1e-6);
        assertEquals(0.0f, b.getData()[0][1], 1e-6);
        assertEquals(0.0f, b.getData()[0][2], 1e-6);
        assertEquals(1.0f, b.getData()[0][3], 1e-6);
        assertEquals(2.0f, b.getData()[0][4], 1e-6);
    }
    
    @Test
    public void testBackward() {
        // 测试反向传播
        Tensor a = new Tensor(new float[][]{{2.0f, 3.0f}}, true);
        Tensor b = new Tensor(new float[][]{{4.0f, 5.0f}}, true);
        
        // loss = mean(mul(a, b))
        Tensor c = Tensor.mul(a, b);
        Tensor loss = Tensor.mean(c);
        
        // 反向传播
        loss.setGrad(1.0f);
        loss.backward();
        
        // 验证梯度
        // loss = mean([8, 15]) = 11.5
        // ∂loss/∂c = [0.5, 0.5]
        // ∂loss/∂a = [0.5*4, 0.5*5] = [2.0, 2.5]
        assertEquals(2.0f, a.getGrad()[0][0], 1e-5);
        assertEquals(2.5f, a.getGrad()[0][1], 1e-5);
        
        // ∂loss/∂b = [0.5*2, 0.5*3] = [1.0, 1.5]
        assertEquals(1.0f, b.getGrad()[0][0], 1e-5);
        assertEquals(1.5f, b.getGrad()[0][1], 1e-5);
    }
    
    @Test
    public void testLogsoftmax() {
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}}, true);
        Tensor b = Tensor.logsoftmax(a);
        
        // 验证logsoftmax的输出
        assertTrue(b.getData()[0][0] < 0);
        assertTrue(b.getData()[0][1] < 0);
        // 第二个值应该大于第一个值（因为输入更大）
        assertTrue(b.getData()[0][1] > b.getData()[0][0]);
    }
    
    @Test
    public void testZeroGrad() {
        Tensor a = new Tensor(new float[][]{{1.0f, 2.0f}}, true);
        a.getGrad()[0][0] = 5.0f;
        a.getGrad()[0][1] = 6.0f;
        
        a.zeroGrad();
        
        assertEquals(0.0f, a.getGrad()[0][0], 1e-6);
        assertEquals(0.0f, a.getGrad()[0][1], 1e-6);
    }
}

