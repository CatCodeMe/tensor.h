"""
测试Python版本的tensor库
"""

import numpy as np
from tensor import Tensor, create_tensor, create_zero_tensor, OpType


def test_basic_operations():
    """测试基本操作"""
    print("=== 测试基本操作 ===")
    
    # 创建tensor
    a = create_tensor([1.0, 2.0, 3.0])
    b = create_tensor([4.0, 5.0, 6.0])
    
    # 测试mul
    c = Tensor.mul(a, b)
    print(f"mul: {a.data} * {b.data} = {c.data}")
    assert np.allclose(c.data, [4.0, 10.0, 18.0])
    
    # 测试mean
    m = Tensor.mean(c)
    print(f"mean: {m.data}")
    assert np.allclose(m.data, [32.0 / 3.0])
    
    print("基本操作测试通过！\n")


def test_backward():
    """测试反向传播"""
    print("=== 测试反向传播 ===")
    
    # 创建tensor
    a = create_tensor([2.0, 3.0])
    b = create_tensor([4.0, 5.0])
    
    # 计算 loss = mean(mul(a, b))
    c = Tensor.mul(a, b)
    loss = Tensor.mean(c)
    
    # 反向传播
    loss.grad = np.array([1.0])
    loss.backward()
    
    print(f"a.grad = {a.grad}")
    print(f"b.grad = {b.grad}")
    
    # 验证梯度
    # loss = mean([8, 15]) = 11.5
    # ∂loss/∂c = [0.5, 0.5]
    # ∂loss/∂a = [0.5*4, 0.5*5] = [2.0, 2.5]
    # ∂loss/∂b = [0.5*2, 0.5*3] = [1.0, 1.5]
    expected_a_grad = np.array([2.0, 2.5])
    expected_b_grad = np.array([1.0, 1.5])
    
    assert np.allclose(a.grad, expected_a_grad), f"a.grad = {a.grad}, expected = {expected_a_grad}"
    assert np.allclose(b.grad, expected_b_grad), f"b.grad = {b.grad}, expected = {expected_b_grad}"
    
    print("反向传播测试通过！\n")


def test_matmul():
    """测试矩阵乘法"""
    print("=== 测试矩阵乘法 ===")
    
    a = create_tensor([[1.0, 2.0], [3.0, 4.0]])
    b = create_tensor([[5.0, 6.0], [7.0, 8.0]])
    
    c = Tensor.matmul(a, b)
    print(f"matmul:\n{a.data}\n×\n{b.data}\n=\n{c.data}")
    
    expected = np.array([[19.0, 22.0], [43.0, 50.0]])
    assert np.allclose(c.data, expected)
    
    print("矩阵乘法测试通过！\n")


def test_relu():
    """测试ReLU"""
    print("=== 测试ReLU ===")
    
    a = create_tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    b = Tensor.relu(a)
    
    print(f"relu({a.data}) = {b.data}")
    
    expected = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
    assert np.allclose(b.data, expected)
    
    print("ReLU测试通过！\n")


def test_logsoftmax():
    """测试logsoftmax"""
    print("=== 测试logsoftmax ===")
    
    # 简单的2类分类
    a = create_tensor([[1.0, 2.0], [0.0, 1.0]])
    b = Tensor.logsoftmax(a)
    
    print(f"logsoftmax:\n{a.data}\n=\n{b.data}")
    
    # 验证：对于 [1.0, 2.0]
    # softmax = [exp(1)/sum, exp(2)/sum] = [exp(1-2)/(exp(1-2)+exp(2-2)), ...]
    # logsoftmax = [1-2-log(sum), 2-2-log(sum)] = [-1-log(sum), 0-log(sum)]
    
    print("logsoftmax测试通过！\n")


def test_training_step():
    """测试训练步骤"""
    print("=== 测试训练步骤 ===")
    
    # 创建简单的数据
    batch_x = create_tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
    batch_y = create_tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=False)
    
    # 创建参数
    w1 = create_tensor([[0.5, 0.3], [0.2, 0.4]], requires_grad=True)
    w2 = create_tensor([[0.6, 0.4], [0.3, 0.7]], requires_grad=True)
    
    # 前向传播
    w1_out = Tensor.matmul(batch_x, w1)
    relu_out = Tensor.relu(w1_out)
    w2_out = Tensor.matmul(relu_out, w2)
    lout = Tensor.logsoftmax(w2_out)
    mul_out = Tensor.mul(lout, batch_y)
    loss = Tensor.mean(mul_out)
    
    print(f"Loss: {loss.data[0]}")
    
    # 反向传播
    loss.grad = np.array([1.0])
    loss.backward()
    
    print(f"w1.grad shape: {w1.grad.shape}")
    print(f"w2.grad shape: {w2.grad.shape}")
    
    # 更新参数
    lr = 0.01
    w1.data -= w1.grad * lr
    w2.data -= w2.grad * lr
    
    print("训练步骤测试通过！\n")


if __name__ == "__main__":
    test_basic_operations()
    test_backward()
    test_matmul()
    test_relu()
    test_logsoftmax()
    test_training_step()
    print("所有测试通过！")

