"""
Python版本的Tensor库实现
基于C语言版本的tensor.h，用Python重新实现
"""

import numpy as np
from typing import List, Optional, Tuple
from enum import IntEnum


class OpType(IntEnum):
    """操作类型枚举"""
    MATMUL = 0
    MEAN = 1
    MUL = 2
    RELU = 3
    LOGSOFTMAX = 4


class Tensor:
    """
    Tensor类：带自动梯度的多维数组
    
    属性：
        data: numpy数组，存储前向传播的值
        grad: numpy数组，存储梯度
        op: 创建此tensor的操作类型
        prevs: 前驱节点列表
        args: 操作的额外参数
    """
    
    def __init__(self, data: np.ndarray, requires_grad: bool = True):
        """
        初始化Tensor
        
        Args:
            data: numpy数组
            requires_grad: 是否需要梯度
        """
        self.data = np.array(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self.op: Optional[OpType] = None
        self.prevs: List['Tensor'] = []
        self.args: List = []
        self.requires_grad = requires_grad
    
    @property
    def shape(self) -> Tuple[int, ...]:
        """返回tensor的shape"""
        return self.data.shape
    
    @property
    def size(self) -> int:
        """返回tensor的元素总数"""
        return self.data.size
    
    @property
    def ndim(self) -> int:
        """返回tensor的维度数"""
        return self.data.ndim
    
    def backward(self):
        """
        反向传播，计算梯度
        
        注意：需要先设置loss的grad为1.0
        """
        if not self.requires_grad:
            return
        
        # 调用对应操作的backward函数
        if self.op == OpType.MUL:
            self._mul_backward()
        elif self.op == OpType.MEAN:
            self._mean_backward()
        elif self.op == OpType.MATMUL:
            self._matmul_backward()
        elif self.op == OpType.RELU:
            self._relu_backward()
        elif self.op == OpType.LOGSOFTMAX:
            self._logsoftmax_backward()
        
        # 递归处理前驱节点
        for prev in self.prevs:
            if prev.requires_grad:
                prev.backward()
    
    def zero_grad(self):
        """清零梯度"""
        if self.grad is not None:
            self.grad.fill(0.0)
    
    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"
    
    # ========== Forward操作 ==========
    
    @staticmethod
    def mul(a: 'Tensor', b: 'Tensor') -> 'Tensor':
        """逐元素乘法"""
        result = Tensor(a.data * b.data, requires_grad=a.requires_grad or b.requires_grad)
        result.op = OpType.MUL
        result.prevs = [a, b]
        return result
    
    @staticmethod
    def mean(t: 'Tensor') -> 'Tensor':
        """计算平均值"""
        result = Tensor(np.array([np.mean(t.data)]), requires_grad=t.requires_grad)
        result.op = OpType.MEAN
        result.prevs = [t]
        return result
    
    @staticmethod
    def matmul(a: 'Tensor', b: 'Tensor') -> 'Tensor':
        """矩阵乘法"""
        result = Tensor(np.matmul(a.data, b.data), requires_grad=a.requires_grad or b.requires_grad)
        result.op = OpType.MATMUL
        result.prevs = [a, b]
        return result
    
    @staticmethod
    def relu(t: 'Tensor') -> 'Tensor':
        """ReLU激活函数"""
        result = Tensor(np.maximum(t.data, 0), requires_grad=t.requires_grad)
        result.op = OpType.RELU
        result.prevs = [t]
        return result
    
    @staticmethod
    def logsoftmax(t: 'Tensor') -> 'Tensor':
        """
        对数softmax
        
        输入shape: (B, C)，其中B是batch size，C是类别数
        """
        # 数值稳定性：减去最大值
        max_val = np.max(t.data, axis=-1, keepdims=True)
        exp_val = np.exp(t.data - max_val)
        sum_exp = np.sum(exp_val, axis=-1, keepdims=True)
        result = Tensor(t.data - max_val - np.log(sum_exp), requires_grad=t.requires_grad)
        result.op = OpType.LOGSOFTMAX
        result.prevs = [t]
        return result
    
    # ========== Backward操作 ==========
    
    def _mul_backward(self):
        """mul操作的backward"""
        if len(self.prevs) != 2:
            return
        a, b = self.prevs[0], self.prevs[1]
        if a.requires_grad:
            a.grad += self.grad * b.data
        if b.requires_grad:
            b.grad += self.grad * a.data
    
    def _mean_backward(self):
        """mean操作的backward"""
        if len(self.prevs) != 1:
            return
        prev = self.prevs[0]
        if prev.requires_grad:
            prev.grad += np.full_like(prev.data, self.grad[0] / prev.size)
    
    def _matmul_backward(self):
        """matmul操作的backward"""
        if len(self.prevs) != 2:
            return
        a, b = self.prevs[0], self.prevs[1]
        
        # ∂L/∂A = (∂L/∂C) × B^T
        if a.requires_grad:
            a.grad += np.matmul(self.grad, b.data.T)
        
        # ∂L/∂B = A^T × (∂L/∂C)
        if b.requires_grad:
            b.grad += np.matmul(a.data.T, self.grad)
    
    def _relu_backward(self):
        """relu操作的backward"""
        if len(self.prevs) != 1:
            return
        prev = self.prevs[0]
        if prev.requires_grad:
            # 梯度只在x>0时传播
            mask = (prev.data > 0).astype(np.float32)
            prev.grad += self.grad * mask
    
    def _logsoftmax_backward(self):
        """logsoftmax操作的backward"""
        if len(self.prevs) != 1:
            return
        prev = self.prevs[0]
        if prev.requires_grad:
            # 计算softmax
            softmax = np.exp(self.data)
            # 计算梯度的和
            grad_sum = np.sum(self.grad, axis=-1, keepdims=True)
            # 梯度 = 输出梯度 - softmax * 梯度之和
            prev.grad += self.grad - softmax * grad_sum


# 便捷函数
def create_tensor(data, requires_grad=True):
    """创建tensor的便捷函数"""
    return Tensor(data, requires_grad=requires_grad)


def create_zero_tensor(shape, requires_grad=True):
    """创建零tensor的便捷函数"""
    return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad)

