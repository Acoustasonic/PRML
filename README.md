# Pattern Recognition and Machine Learning Coursework

This repository organizes a Pattern Recognition and Machine Learning course portfolio for resume and GitHub presentation. It contains ordered lecture materials, algorithm assignments, a final CUB-200 image classification project, and review notes.

## Repository Layout

```text
PRML/
  01_course_materials/        # Ordered lecture slides and course requirements, kept local by .gitignore
  02_programming_assignments/ # SVM, decision tree, MLP, K-means, PCA assignments
  03_final_project/           # CUB-200 classification project
  04_docs/                    # Review outline, chapter notes, external references
  99_original_archives/       # Original submission packages, kept local by .gitignore
```

## Highlights

- Implemented and analyzed classical PRML algorithms: SVM, ID3/C4.5 decision trees, K-means, PCA, and a NumPy MLP.
- Built a final image classification project on CUB-200 with two tracks:
  - traditional feature classification with manually implemented Softmax Regression;
  - deep image classification with a PyTorch SE-ResNet-style CNN trained from scratch.
- Organized course content into a chapter-by-chapter review map with code connections.
- Added publishing notes so large datasets, raw archives, checkpoints, and caches are not pushed to GitHub.

## Course Order

| Order | Topic | File |
|---|---|---|
| 01 | Course introduction | `01_course_materials/01_课程绪论.pdf` |
| 02 | Linear models | `01_course_materials/02_线性模型.pdf` |
| 03 | Support vector machines | `01_course_materials/03_支持向量机.pdf` |
| 03a | Lagrange duality supplement | `01_course_materials/03a_拉格朗日对偶性_补充材料.pdf` |
| 04 | Decision trees | `01_course_materials/04_决策树.pdf` |
| 05 | Bayesian classification | `01_course_materials/05_贝叶斯分类.pdf` |
| 06 | Neural networks | `01_course_materials/06_神经网络.pdf` |
| 07 | Ensemble learning | `01_course_materials/07_集成学习.pdf` |
| 08 | Data clustering | `01_course_materials/08_数据聚类.pdf` |
| 09 | Dimensionality reduction | `01_course_materials/09_数据降维.pdf` |
| 10 | Feature selection | `01_course_materials/10_特征选择.pdf` |
| 11 | Metric learning | `01_course_materials/11_度量学习.pdf` |
| 12 | PRML system applications | `01_course_materials/12_模式识别系统应用.pdf` |

## Assignments

| Order | Assignment | Main code | Course chapters |
|---|---|---|---|
| 01 | SVM classification | `02_programming_assignments/01_svm/code/svm.py` | Ch.2, Ch.3 |
| 02 | Decision tree | `02_programming_assignments/02_decision_tree/tree.py` | Ch.4, Ch.10 |
| 03 | NumPy MLP | `02_programming_assignments/03_mlp/mlp.py` | Ch.2, Ch.6 |
| 04 | K-means clustering | `02_programming_assignments/04_kmeans/code/kmeans.py` | Ch.8, Ch.9 |
| 05 | PCA eigenfaces | `02_programming_assignments/05_pca/code/pca.py` | Ch.9, Ch.12 |

## Final Project

See `03_final_project/README.md`.

The project targets CUB-200 image classification. The notebook includes:

- a 10-class traditional feature classifier using Softmax Regression on `.pt` feature vectors;
- a 200-class CNN classifier using image input, data augmentation, SE blocks, Adam, label smoothing, and learning-rate scheduling.

Data and model checkpoints are intentionally excluded from Git. Follow the data layout in `03_final_project/DATA.md`.

## Review Documents

- `04_docs/01_review_outline.md`: fastest review route and priority map.
- `04_docs/02_chapter_notes.md`: detailed chapter explanations and code review focus.
- `04_docs/03_external_references.md`: official web references that supplement each chapter.
- `04_docs/04_github_publish_checklist.md`: publishing checklist before pushing.

## Environment

```bash
pip install -r requirements.txt
```

The classical assignments mainly use NumPy, scikit-learn, and Matplotlib. The final CNN project also needs PyTorch and TorchVision.

## Notes Before Publishing

- Original zip submissions are archived under `99_original_archives/` and ignored by Git.
- Course PDFs and report PDFs are kept locally but ignored by Git because they may contain private information or course-owned content.
- Large datasets, image folders, `.pt` feature files, model weights, and caches are ignored.
- Review PDFs manually before changing `.gitignore` to publish them.
