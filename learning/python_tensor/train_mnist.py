"""
使用Python版本的tensor库训练MNIST模型
"""

import numpy as np
from tensor import Tensor, create_tensor, create_zero_tensor
from torchvision import datasets, transforms
import torch


def load_mnist_data():
    """加载MNIST数据集"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    
    # 转换为numpy数组
    x_data = []
    y_data = []
    
    for i in range(len(trainset)):
        img, label = trainset[i]
        # 展平图像 (1, 28, 28) -> (784,)
        x_data.append(img.numpy().flatten())
        # One-hot编码
        y_onehot = np.zeros(10)
        y_onehot[label] = 1.0
        y_data.append(y_onehot)
    
    x_data = np.array(x_data, dtype=np.float32)
    y_data = np.array(y_data, dtype=np.float32)
    
    return x_data, y_data


def kaiming_uniform(fan_in):
    """Kaiming均匀初始化"""
    gain = np.sqrt(2.0)
    std = gain / np.sqrt(fan_in)
    bound = np.sqrt(3.0) * std
    return np.random.uniform(-bound, bound)


def get_random_batch(x_data, y_data, batch_size):
    """随机选择一批数据"""
    indices = np.random.choice(len(x_data), batch_size, replace=False)
    batch_x = x_data[indices]
    batch_y = y_data[indices]
    return batch_x, batch_y


def train():
    """训练函数"""
    print("加载MNIST数据...")
    x_data, y_data = load_mnist_data()
    print(f"数据加载完成: {x_data.shape}, {y_data.shape}")
    
    # 创建参数
    print("初始化参数...")
    w1_data = np.array([[kaiming_uniform(784) for _ in range(128)] for _ in range(784)], dtype=np.float32)
    w2_data = np.array([[kaiming_uniform(128) for _ in range(10)] for _ in range(128)], dtype=np.float32)
    
    w1 = create_tensor(w1_data, requires_grad=True)
    w2 = create_tensor(w2_data, requires_grad=True)
    
    # 训练参数
    batch_size = 128
    learning_rate = 0.005
    num_epochs = 5000
    
    print(f"开始训练: batch_size={batch_size}, lr={learning_rate}, epochs={num_epochs}")
    
    for epoch in range(num_epochs):
        # 选择一批数据
        batch_x_data, batch_y_data = get_random_batch(x_data, y_data, batch_size)
        batch_x = create_tensor(batch_x_data, requires_grad=False)
        batch_y = create_tensor(batch_y_data, requires_grad=False)
        
        # 前向传播
        w1_out = Tensor.matmul(batch_x, w1)
        relu_out = Tensor.relu(w1_out)
        w2_out = Tensor.matmul(relu_out, w2)
        lout = Tensor.logsoftmax(w2_out)
        mul_out = Tensor.mul(lout, batch_y)
        loss = Tensor.mean(mul_out)
        
        # 反向传播
        loss.grad = np.array([1.0])
        loss.backward()
        
        # 打印损失
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: loss = {loss.data[0]:.6f}")
        
        # 更新参数
        w1.data -= w1.grad * learning_rate
        w2.data -= w2.grad * learning_rate
        
        # 清零梯度
        w1.zero_grad()
        w2.zero_grad()
    
    print("训练完成！")
    return w1, w2


if __name__ == "__main__":
    w1, w2 = train()

