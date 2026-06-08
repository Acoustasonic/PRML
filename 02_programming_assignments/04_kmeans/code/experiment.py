import numpy as np
import matplotlib.pyplot as plt
from dataset import Dataset
from kmeans import KMeans, project

def run_experiment():
    np.random.seed(42)

    print("Loading dataset...")
    # Assuming we are running from the 'code' directory
    data = Dataset('../celeba', 0.2, False, True)
    train_imgs = data.get_train_imgs()
    train_ids = data.get_train_ids()
    test_imgs = data.get_test_imgs()
    test_ids = data.get_test_ids()

    print("Loading projection matrix...")
    projection_matrix = np.load('projection_matrix.npy')
    train_feats = project(projection_matrix, train_imgs)
    test_feats = project(projection_matrix, test_imgs)

    k_values = [5, 10, 20, 30, 35, 40, 50, 60, 70, 100, 150, 200, 250]
    train_accuracies = []
    test_accuracies = []

    print(f"{'K':<5} {'Train Acc':<10} {'Test Acc':<10}")
    print("-" * 30)

    for k in k_values:
        # Set seed based on k to ensure reproducibility for this specific k,
        # regardless of the order or other values in k_values.
        np.random.seed(42 + k)
        
        kmeans = KMeans(train_feats, k)
        kmeans.fit(100)
        kmeans.assign_label(train_ids)
        
        train_acc = kmeans.predict(train_feats, train_ids)
        test_acc = kmeans.predict(test_feats, test_ids)
        
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        
        print(f"{k:<5} {train_acc:<10.4f} {test_acc:<10.4f}")

    # Plotting results (optional, but good for report)
    # plt.figure()
    # plt.plot(k_values, train_accuracies, label='Train Accuracy')
    # plt.plot(k_values, test_accuracies, label='Test Accuracy')
    # plt.xlabel('Number of Clusters (K)')
    # plt.ylabel('Accuracy')
    # plt.title('K-Means Accuracy vs Number of Clusters')
    # plt.legend()
    # plt.savefig('kmeans_accuracy.png')
    # print("Plot saved to kmeans_accuracy.png")

if __name__ == "__main__":
    run_experiment()
