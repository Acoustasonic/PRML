import numpy as np
from dataset import Dataset


class KMeans:

    def __init__(self, x, num_clusters):
        self.img_shape = x.shape[1:]
        self.num_samples = x.shape[0]
        x = x.reshape((self.num_samples, -1))
        self.x = x
        self.dimension = x.shape[1]
        self.num_cluster = num_clusters
        self.reset_params()
    
    def reset_params(self):
        self.mu = self.x[np.random.choice(self.num_samples, self.num_cluster, False)]
        self.cls = np.zeros((self.num_samples, ), dtype=np.int32)
        
    def assign_cluster(self):
        ## TODO 1: Update self.cls

        distance = self.x[:, None, :] - self.mu[None, :, :]
        distance = np.linalg.norm(distance, 2, -1)
        self.cls = np.argmin(distance, -1)

    def update_cluster(self):
        ## TODO 2: Update self.mu
        for i in range(self.num_cluster):
            mask = (self.cls == i)
            if np.any(mask):
                self.mu[i] = np.mean(self.x[mask], axis=0)

    def fit(self, max_iter=100):
        self.reset_params()
        for _ in range(max_iter):
            self.assign_cluster()
            self.update_cluster()
        self.assign_cluster()

    def assign_label(self, ids):
        cluster_ids = {}
        for i in range(self.num_cluster):
            ## TODO 3: Determine the id for the ith cluster by majority voting
            mask = (self.cls == i)
            
            if np.any(mask):
                labels = ids[mask]
                values, counts = np.unique(labels, return_counts=True)
                cluster_id = values[np.argmax(counts)]
            else:
                cluster_id = ids[0]

            cluster_ids[i] = cluster_id
        self.cluster_ids = cluster_ids
    
    def predict(self, datas, ids):
        distance = datas[:, None, :] - self.mu[None, :, :]
        distance = np.linalg.norm(distance, 2, -1)
        cls = np.argmin(distance, -1)

        pred_ids = [self.cluster_ids[i] for i in cls]
        correct = [pred_id == id for pred_id, id in zip(pred_ids, ids)]
        correct = np.array(correct)
        accuracy = np.sum(correct) / len(correct)

        return accuracy


def project(projection_matrix, data):
    data = np.dot(projection_matrix, np.transpose(
        data.reshape(data.shape[0], -1)))
    data = np.transpose(data)
    return data


if __name__ == "__main__":

    np.random.seed(42)

    data = Dataset('../celeba', 0.2, False, True)
    train_imgs = data.get_train_imgs()
    train_ids = data.get_train_ids()
    test_imgs = data.get_test_imgs()
    test_ids = data.get_test_ids()

    ## do dimension reduction
    # NOTE that this projection_matrix can be derived from dimension reduction,
    # Leave it alone for now.
    projection_matrix = np.load('projection_matrix.npy')
    train_feats = project(projection_matrix, train_imgs)
    test_feats = project(projection_matrix, test_imgs)

    kmeans = KMeans(train_feats, 25)
    kmeans.fit(100)
    kmeans.assign_label(train_ids)
    print('train accuracy: ', kmeans.predict(train_feats, train_ids))
    print('test accuracy: ', kmeans.predict(test_feats, test_ids))
