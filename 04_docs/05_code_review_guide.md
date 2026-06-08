# Code Review Guide

## SVM Assignment

Path: `02_programming_assignments/01_svm/`

Main files:

- `code/dataset.py`: loads CelebA attributes, labels, image arrays, and train/test split.
- `code/svm.py`: selects attributes as features, standardizes them, trains `sklearn.svm.SVC`, and reports misclassified samples plus accuracy.

Review points:

- `StandardScaler.fit` is called only on training features, then reused on test features.
- `SVC(kernel='poly', C=1.0, gamma=50)` uses a polynomial kernel. Large `gamma` can overfit, so compare with linear/RBF if tuning.
- The TODO comment mentions raw image flattening; current implementation uses attribute vectors.

## Decision Tree Assignment

Path: `02_programming_assignments/02_decision_tree/`

Main files:

- `tree.py`: experiment entrypoint for melon and CelebA datasets.
- `treeFunc.py`: dataset reading, entropy-related helpers, tree construction, classification, pruning, and accuracy.
- `treePlotter.py`: tree visualization.

Review points:

- ID3 chooses features by information gain.
- C4.5 uses gain ratio to reduce preference for high-cardinality features.
- Pre-pruning stops tree growth early; post-pruning first grows a full tree then removes low-value branches.
- If a test branch value is unseen, classification needs a fallback label.

## MLP Assignment

Path: `02_programming_assignments/03_mlp/mlp.py`

Main components:

- `Layer.forward`: appends bias, computes linear transform, applies sigmoid/tanh/none.
- `Layer.backward`: applies activation derivative, computes gradients for weights and previous layer.
- `Model.forward`: chains input, hidden, and output layers, then applies Softmax.
- `Model.backward`: starts from `p - Y` and propagates gradients backward.

Review points:

- Weight initialization uses zeros, which is not ideal for hidden layers because it can cause symmetry.
- Softmax does not subtract max logits, so very large logits may overflow.
- The code is useful for learning BP, but a production implementation should add random initialization and numerical stability.

## K-means Assignment

Path: `02_programming_assignments/04_kmeans/`

Main files:

- `code/kmeans.py`: `KMeans` class, projection helper, single-run experiment.
- `code/experiment.py`: runs different `K` values and prints train/test accuracy.
- `code/projection_matrix.npy`: PCA projection matrix used before clustering.

Review points:

- `assign_cluster` computes a full pairwise distance matrix and picks nearest centroid.
- `update_cluster` recomputes each centroid as the mean of assigned samples.
- `assign_label` maps clusters to identities by majority vote.
- Empty clusters fall back to the first identity; this is simple but can bias results.

## PCA Assignment

Path: `02_programming_assignments/05_pca/`

Main files:

- `code/pca.py`: covariance matrix, eigendecomposition, sorting, projection, reconstruction.
- `pictures/`: eigenfaces, eigenvalue curves, and reconstruction examples.

Review points:

- Data is centered before covariance computation.
- Eigenvectors are sorted by descending eigenvalue.
- `project_matrix` stores the first `n_components` eigenvectors.
- Reconstruction quality improves as `n_components` increases.

## Final Project

Path: `03_final_project/`

Main files:

- `01_cub200_image_classification.ipynb`: original notebook workflow.
- `src/prml_project/data.py`: image and `.pt` feature loaders.
- `src/prml_project/softmax_regression.py`: traditional 10-class feature classifier.
- `src/prml_project/models.py`: SE-ResNet-style CNN.
- `src/prml_project/train_softmax.py`: task 1 CLI.
- `src/prml_project/train_cnn.py`: task 2 CLI.

Review points:

- Task 1 uses feature vectors and Softmax Regression, not SVM.
- Task 2 trains from raw RGB images without pretrained weights, matching the course requirement.
- `CrossEntropyLoss(label_smoothing=0.1)` reduces overconfidence.
- `MultiStepLR` lowers the learning rate after fixed milestones.
- Checkpoints are ignored by Git; rerun training to regenerate them.

