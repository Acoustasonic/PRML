# PRML Fast Review Outline

目标：用最快速度恢复课程主线，能看懂课件、讲清代码、解释大作业。

## 0. 最短复习顺序

优先级按“考试/面试价值 + 代码关联 + 大作业价值”排序。

| Priority | Chapters | Why |
|---|---|---|
| P0 | Ch.2 线性模型 | Softmax、交叉熵、梯度下降是 MLP 和大作业任务一的基础 |
| P0 | Ch.3 SVM + 对偶性补充 | 课程核心分类器，涉及间隔、对偶、KKT、核函数 |
| P0 | Ch.4 决策树 | 信息增益、增益率、剪枝是小作业代码重点 |
| P0 | Ch.5 贝叶斯分类 | 后验、风险、判别函数是理论题高频点 |
| P0 | Ch.6 神经网络 | MLP 反向传播和大作业 CNN 主线 |
| P0 | Ch.8 数据聚类 | K-means 和 EM 是无监督学习重点 |
| P0 | Ch.9 数据降维 | PCA 是小作业和 K-means 前处理的核心 |
| P1 | Ch.7 集成学习 | Bagging、Boosting、随机森林，适合补充系统理解 |
| P1 | Ch.10 特征选择 | 降维/选择差异、过滤式/包裹式/嵌入式 |
| P1 | Ch.11 度量学习 | 距离度量、KNN、马氏距离、FaceNet 思想 |
| P1 | Ch.12 系统应用 | 串联分类、聚类、降维、度量学习，适合面试表达 |
| P2 | Ch.1 绪论 | 了解课程范围即可 |

## 1. 两天速通计划

### Day 1: 分类器主线

1. Ch.2：线性回归、Logistic、Softmax、交叉熵。
2. Ch.3：最大间隔、软间隔、核函数、KKT。
3. Ch.4：熵、信息增益、C4.5、剪枝。
4. Ch.5：贝叶斯公式、最小错误率、最小风险、正态分布判别。
5. 对照代码：
   - `02_programming_assignments/01_svm/code/svm.py`
   - `02_programming_assignments/02_decision_tree/treeFunc.py`
   - `03_final_project/01_cub200_image_classification.ipynb` 的 Softmax Regression 部分

### Day 2: 表征学习和项目主线

1. Ch.6：感知机、MLP、BP、CNN、ResNet。
2. Ch.8：K-means、聚类评价、GMM/EM。
3. Ch.9：PCA、协方差、特征值分解、重构。
4. Ch.7/10/11/12 快速串联。
5. 对照代码：
   - `02_programming_assignments/03_mlp/mlp.py`
   - `02_programming_assignments/04_kmeans/code/kmeans.py`
   - `02_programming_assignments/05_pca/code/pca.py`
   - `03_final_project/01_cub200_image_classification.ipynb` 的 CNN 部分

## 2. 代码复习重点

| Code | Must explain |
|---|---|
| SVM | Why standardization matters; how `C`, `gamma`, and kernel affect margin and overfitting |
| Decision tree | Entropy, information gain, gain ratio, recursive splitting, pre/post pruning |
| MLP | Linear layer, activation, Softmax, cross entropy, backpropagation, learning-rate decay |
| K-means | Random initialization, distance matrix, assignment, centroid update, majority vote |
| PCA | Centering, covariance, eigendecomposition, sorted components, projection, reconstruction |
| Final project | Difference between feature-vector classifier and image CNN; why no pretrained weights; how augmentation and SE blocks help |

## 3. 最后刷题

看 `01_course_materials/13_习题课_2025秋.pdf`，重点做：

- Softmax 二分类退化为 Logistic 的推导；
- 决策树信息增益计算；
- 贝叶斯后验和判别边界；
- FPR/TPR/FNR/TNR；
- SVM 对偶、KKT、支持向量计算。

