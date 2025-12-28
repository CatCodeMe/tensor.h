#include <stdio.h>
#include <stdlib.h>
#include "../tensor.h"

// 练习1：手动计算strides
void practice_calculate_strides() {
    printf("=== 练习1：计算Strides ===\n\n");
    
    // 示例1：shape = [3, 4]
    int shape1[] = {3, 4};
    int ndim1 = 2;
    int strides1[2];
    int s = 1;
    for (int i = ndim1 - 1; i >= 0; i--) {
        strides1[i] = s;
        s *= shape1[i];
    }
    printf("shape = [3, 4]\n");
    printf("strides = [%d, %d]\n", strides1[0], strides1[1]);
    printf("解释：在维度0（行）移动1步 = 在1D数组中移动%d步\n", strides1[0]);
    printf("      在维度1（列）移动1步 = 在1D数组中移动%d步\n\n", strides1[1]);
    
    // 示例2：shape = [2, 3, 4]
    int shape2[] = {2, 3, 4};
    int ndim2 = 3;
    int strides2[3];
    s = 1;
    for (int i = ndim2 - 1; i >= 0; i--) {
        strides2[i] = s;
        s *= shape2[i];
    }
    printf("shape = [2, 3, 4]\n");
    printf("strides = [%d, %d, %d]\n", strides2[0], strides2[1], strides2[2]);
    printf("解释：在维度0移动1步 = 移动%d步（跨越一个2D切片）\n", strides2[0]);
    printf("      在维度1移动1步 = 移动%d步（跨越一行）\n", strides2[1]);
    printf("      在维度2移动1步 = 移动%d步（一个元素）\n\n", strides2[2]);
}

// 练习2：通过strides访问元素
void practice_access_with_strides() {
    printf("=== 练习2：使用Strides访问元素 ===\n\n");
    
    // 创建一个2D数组 shape = [3, 4]
    float data[] = {10, 11, 12, 13, 
                    20, 21, 22, 23, 
                    30, 31, 32, 33};
    int shape[] = {3, 4};
    int strides[] = {4, 1};
    
    printf("数据（1D数组）：\n");
    for (int i = 0; i < 12; i++) {
        printf("%.0f ", data[i]);
    }
    printf("\n\n");
    
    printf("作为2D数组 [3, 4]：\n");
    for (int i = 0; i < 3; i++) {
        printf("  行%d: ", i);
        for (int j = 0; j < 4; j++) {
            int pos = i * strides[0] + j * strides[1];
            printf("%.0f ", data[pos]);
        }
        printf("\n");
    }
    printf("\n");
    
    // 测试访问特定位置
    printf("访问特定位置：\n");
    int test_cases[][2] = {{0, 2}, {1, 1}, {2, 3}};
    for (int t = 0; t < 3; t++) {
        int i = test_cases[t][0];
        int j = test_cases[t][1];
        int pos = i * strides[0] + j * strides[1];
        printf("  [%d, %d] -> index=%d -> value=%.0f\n", i, j, pos, data[pos]);
    }
    printf("\n");
}

// 练习3：理解strides在矩阵乘法中的作用
void practice_strides_in_matmul() {
    printf("=== 练习3：Strides在矩阵乘法中的应用 ===\n\n");
    
    // 矩阵A: shape = [2, 3]
    float a_data[] = {1, 2, 3,
                      4, 5, 6};
    int a_shape[] = {2, 3};
    int a_strides[] = {3, 1};
    
    // 矩阵B: shape = [3, 2]
    float b_data[] = {7, 8,
                      9, 10,
                      11, 12};
    int b_shape[] = {3, 2};
    int b_strides[] = {2, 1};
    
    printf("矩阵A [2, 3]：\n");
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            int pos = i * a_strides[0] + j * a_strides[1];
            printf("%.0f ", a_data[pos]);
        }
        printf("\n");
    }
    printf("\n");
    
    printf("矩阵B [3, 2]：\n");
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 2; j++) {
            int pos = i * b_strides[0] + j * b_strides[1];
            printf("%.0f ", b_data[pos]);
        }
        printf("\n");
    }
    printf("\n");
    
    // 计算 C = A * B, C的shape = [2, 2]
    printf("计算 C[0, 0] = A[0, :] · B[:, 0]：\n");
    float c00 = 0;
    for (int k = 0; k < 3; k++) {
        int pos_a = 0 * a_strides[0] + k * a_strides[1];  // A[0, k]
        int pos_b = k * b_strides[0] + 0 * b_strides[1];    // B[k, 0]
        printf("  k=%d: A[0,%d]=%.0f * B[%d,0]=%.0f = %.0f\n", 
               k, k, a_data[pos_a], k, b_data[pos_b], a_data[pos_a] * b_data[pos_b]);
        c00 += a_data[pos_a] * b_data[pos_b];
    }
    printf("  C[0,0] = %.0f\n\n", c00);
    
    printf("这就是matmul函数中使用strides的方式！\n");
}

int main() {
    practice_calculate_strides();
    practice_access_with_strides();
    practice_strides_in_matmul();
    return 0;
}

