# External References

这些补充资料优先选官方文档或一手资料，用来补全课件之外的实现细节。

## Core References

| Course topic | Reference | Why it helps |
|---|---|---|
| SVM | scikit-learn SVM User Guide: https://scikit-learn.org/stable/modules/svm.html | 补充 `SVC`、kernel、support vectors、多分类策略、参数含义 |
| Decision tree | scikit-learn Decision Trees: https://scikit-learn.org/stable/modules/tree.html | 补充分类树、回归树、 impurity、剪枝和实现限制 |
| Bayesian classification | scikit-learn Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html | 补充贝叶斯公式、MAP、GaussianNB、MultinomialNB、平滑 |
| Ensemble learning | scikit-learn Ensembles: https://scikit-learn.org/stable/modules/ensemble.html | 补充 Random Forest、Boosting、Stacking、Bagging |
| K-means / clustering | scikit-learn Clustering: https://scikit-learn.org/stable/modules/clustering.html | 补充 K-means、层次聚类、DBSCAN、聚类评价 |
| PCA / decomposition | scikit-learn Decomposition: https://scikit-learn.org/stable/modules/decomposition.html | 补充 PCA、SVD、NMF、ICA 等降维模型 |
| Feature selection | scikit-learn Feature Selection: https://scikit-learn.org/stable/modules/feature_selection.html | 补充过滤式、模型式、递归特征消除 |
| Metric learning | scikit-learn Nearest Neighbors: https://scikit-learn.org/stable/modules/neighbors.html | 从 KNN 和距离度量进入度量学习 |
| Deep metric learning | FaceNet paper: https://arxiv.org/abs/1503.03832 | 补充 embedding、triplet loss、人脸识别与聚类应用 |
| Neural networks | PyTorch build-model tutorial: https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html | 补充 `nn.Module`、forward、layers、device 使用 |
| CNN image classification | PyTorch classifier tutorial: https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html | 补充图像分类训练循环、loss、optimizer、evaluation |
| CUB-200 dataset | Caltech CUB-200-2011: https://www.vision.caltech.edu/datasets/cub_200_2011/ | 大作业鸟类分类任务的公开数据集背景 |

## Chapter-by-Chapter Supplement

| Chapter | Supplement |
|---|---|
| Ch.1 绪论 | 复习时不用扩展太多，重点看机器学习任务分类和系统组成 |
| Ch.2 线性模型 | 查 scikit-learn linear models；重点理解 regularization、Logistic、multiclass |
| Ch.3 SVM | 重点看 scikit-learn SVM 的 kernel、support vectors、`C`、`gamma` |
| Ch.4 决策树 | 看 scikit-learn tree 的 impurity 和 pruning，和手写 ID3/C4.5 对比 |
| Ch.5 贝叶斯分类 | 看 scikit-learn Naive Bayes 作为工程补充；理论仍以课件公式为主 |
| Ch.6 神经网络 | 看 PyTorch 模型构建和分类器教程，映射到大作业 CNN |
| Ch.7 集成学习 | 看 scikit-learn ensemble，整理 Bagging/Boosting/Random Forest 差异 |
| Ch.8 聚类 | 看 scikit-learn clustering 的 KMeans、GMM、评价指标 |
| Ch.9 降维 | 看 scikit-learn decomposition 的 PCA/SVD，再对照手写 PCA |
| Ch.10 特征选择 | 看 scikit-learn feature selection 的 filter、wrapper、embedded 方法 |
| Ch.11 度量学习 | 可从 nearest-neighbor 距离度量入手，再扩展到 FaceNet、Siamese/Triplet 思想 |
| Ch.12 应用 | 用 CUB-200 和人脸识别案例串联完整 PRML pipeline |

## Practical Review Questions

- SVM 为什么在高维特征上有效？什么时候 kernel 会过拟合？
- 决策树为什么容易过拟合？预剪枝和后剪枝有什么差别？
- PCA 的主成分为什么对应最大方差方向？
- K-means 和 GMM/EM 的相似点是什么？
- Softmax Regression 和 SVM 都能做分类，它们的优化目标有什么不同？
- CNN 从头训练和使用预训练权重的差别是什么？课程为什么禁止预训练？

Access date: 2026-06-08.
