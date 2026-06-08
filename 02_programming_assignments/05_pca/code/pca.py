import numpy as np
import matplotlib.pyplot as plt
from dataset import Dataset

class PCA(object):
    """PCA Class"""
    def __init__(self, x, n_components=None):
        self.img_shape = x.shape[1:]
        x = x.reshape((x.shape[0], -1))
        self.x = x
        self.dimension = x.shape[1]
        if n_components and n_components >= self.dimension:
            raise ValueError("n_components error")
        self.n_components = n_components
        
    def cov(self, x):
        N = x.shape[0]
        x_centered = x - x.mean(axis=0)
        return np.dot(x_centered.T, x_centered) / (N - 1)

    def eigen_decompose(self, cov_matrix):
        eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
        return eigen_values, eigen_vectors.T
                
    def draw_eigen_values(self, eigen_values):
        plt.cla(); plt.clf()
        plt.plot(eigen_values, 'k')
        plt.xlabel('n_components', fontsize=16)
        plt.ylabel('eigen_values', fontsize=16)
        plt.savefig('pca_eigen_values.png')
        plt.close()
    
    def draw_eigen_faces(self, average_face, eigen_faces):
        average_face = (average_face - average_face.min()) / (average_face.max() - average_face.min())
        eigen_faces = (eigen_faces - eigen_faces.min()) / (eigen_faces.max() - eigen_faces.min())
        plt.cla(); plt.clf()
        plt.figure(figsize=(10, 2))
        plt.subplot(2, 10, 1)
        plt.imshow(average_face)
        plt.axis('off')
        for i in range(len(eigen_faces)):
            if i >= 10:
                break
            plt.subplot(2, 10, 10 + i + 1)
            plt.imshow(eigen_faces[i])
            plt.axis('off')
        plt.savefig('pca_eigen_faces.png')
        plt.close()

    def draw_original_and_reconstruct(self, input, recon):
        recon = (recon - input.min()) / (input.max() - input.min())
        input = (input - input.min()) / (input.max() - input.min())
        plt.cla(); plt.clf()
        plt.figure(figsize=(10, 2))
        for i in range(10):
            plt.subplot(2, 10, i + 1)
            plt.imshow(input[i])
            plt.axis('off')
            plt.subplot(2, 10, 10 + i + 1)
            plt.imshow(recon[i])
            plt.axis('off')
        plt.savefig('pca_input_recon.png')
        plt.close()

    def reduce_dimension(self):
        ## N: Number of samples, D: Original dimension, d: reduced dimension

        ## TODO 1: calculate covariance matrix
        # cov_matrix: D, D
        cov_matrix = self.cov(self.x) 

        ## TODO 2: calculate the eigen values and vectors of the covariance matrix
        # eigen_values: D; eigen_vectors: D, D (every row is an eigen vector)
        eigen_values, eigen_vectors = self.eigen_decompose(cov_matrix)
        eigen_values = eigen_values.real
        eigen_vectors = eigen_vectors.real

        ## TODO 3: sort the eigen_values and reorder the eigen vectors accordingly
        idx = np.argsort(eigen_values)[::-1]
        eigen_values = eigen_values[idx]
        eigen_vectors = eigen_vectors[idx]

        ## TODO 4: do projection and finish dimension reduction
        # project_matrix: d, D; result: N, d
        self.mean = self.x.mean(axis=0)
        project_matrix = eigen_vectors[:self.n_components]
        self.project_matrix = project_matrix
        result = np.dot(self.x - self.mean, project_matrix.T)

        ## draw the average face and eigen faces
        # plot all the eigen values in descending order
        self.draw_eigen_values(eigen_values=eigen_values)
        average_face = self.x.mean(axis=0).reshape(self.img_shape)
        eigen_faces = eigen_vectors.reshape((eigen_vectors.shape[0], *self.img_shape))
        eigen_faces = eigen_faces[:self.n_components]
        self.draw_eigen_faces(average_face=average_face, eigen_faces=eigen_faces)

        return result

    def project_and_reconstruct(self, data):
        data = data.reshape((data.shape[0], -1))
        result = np.dot(self.project_matrix, np.transpose(data))
        result = np.transpose(result)

        reconstruct = np.dot(result, self.project_matrix)
        self.draw_original_and_reconstruct(
            data.reshape(data.shape[0], *self.img_shape),
            reconstruct.reshape(reconstruct.shape[0], *self.img_shape))
        return result, reconstruct
    

if __name__ == '__main__':

    data = Dataset('../celeba', 0.2, False, True)
    train_imgs = data.get_train_imgs()
    test_imgs = data.get_test_imgs()

    pca = PCA(train_imgs, 32)
    result = pca.reduce_dimension()
    input, recon = pca.project_and_reconstruct(test_imgs)
