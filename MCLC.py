import numpy as np
import cv2
from skimage.util import random_noise
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax
from time import time

class LCA:
    def __init__(self, image, n_clusters):
        self.original_image = image
        self.image = image
        self.n_clusters = n_clusters
        self.S = np.sqrt((image.shape[0] * image.shape[1]) / n_clusters).astype(np.float32)
        self.S_x = image.shape[1] / np.sqrt(n_clusters)
        self.S_y = image.shape[0] / np.sqrt(n_clusters)

        self.clusters = np.arange(n_clusters)
        self.centers = np.zeros((self.n_clusters, 5), dtype=np.float32) # [C1,C2,C3,x,y]
        self.probs = np.zeros((image.shape[0], image.shape[1], n_clusters), dtype=np.float32)
        self.labels = np.zeros((image.shape[0], image.shape[1], 1), dtype=np.int32)
        self.distances = np.zeros((image.shape[0], image.shape[1], n_clusters), dtype=np.float32) + float('inf')

        self.cluster_id = 0

    def generate_clusters(self ,n_iters, compactness_c=10, compactness_s = 1):

        def find_local_minimum(x, y, cluster_id):
            min_grad = float('inf')

            self.centers[cluster_id, 3] = x
            self.centers[cluster_id, 4] = y

            for i in range(x - 1, x + 2):
                for j in range(y - 1, y + 2):
                    i1 = int(self.image[j + 1, i, 0])
                    i2 = int(self.image[j, i + 1, 0])
                    i3 = int(self.image[j, i, 0])

                    if np.sqrt(np.power(i1 - i3, 2)) + np.sqrt(np.power(i2 - i3, 2)) < min_grad:
                        min_grad = np.abs(i1 - i3) + np.abs(i2 - i3)
                        self.centers[cluster_id, 3] = i
                        self.centers[cluster_id, 4] = j
            self.cluster_id += 1

        def init_centers():
            for x in range(int(self.S_x / 2), self.image.shape[1] - int(self.S_x / 2) + 1, int(self.S_x)):
                for y in range(int(self.S_y / 2), self.image.shape[0] - int(self.S_y / 2) + 1, int(self.S_y)):
                    find_local_minimum(x, y, self.cluster_id)
                    self.centers[self.cluster_id - 1, 0] = self.image[
                        int(self.centers[self.cluster_id - 1, 4]), int(self.centers[self.cluster_id - 1, 3]), 0
                    ]
                    self.centers[self.cluster_id - 1, 1] = self.image[
                        int(self.centers[self.cluster_id - 1, 4]), int(self.centers[self.cluster_id - 1, 3]), 1
                    ]
                    self.centers[self.cluster_id - 1, 2] = self.image[
                        int(self.centers[self.cluster_id - 1, 4]), int(self.centers[self.cluster_id - 1, 3]), 2
                    ]

        init_centers()

        for iter in range(n_iters):
            print(f"  - LCA Iteration: {iter}")
            for c in range(0, self.n_clusters):
                # Координаты центра и границы (оставляем ваш расчет)
                x_c, y_c = self.centers[c, 3], self.centers[c, 4]
                h, w = self.image.shape[:2]

                x_min, x_max = int(max(x_c - 2 * self.S_x, 0)), int(min(x_c + 2 * self.S_x, w))
                y_min, y_max = int(max(y_c - 2 * self.S_y, 0)), int(min(y_c + 2 * self.S_y, h))

                roi_img = np.float32(self.image[y_min:y_max, x_min:x_max])

                D_c = np.sum((roi_img - self.centers[c, :3]) ** 2, axis=2)

                yy, xx = np.mgrid[y_min:y_max, x_min:x_max].astype(np.float32)
                D_s = ((xx - x_c) / w) ** 2 + ((yy - y_c) / h) ** 2

                self.distances[y_min:y_max, x_min:x_max, c] = np.sqrt(D_c / compactness_c**2 +
                                                                      D_s / (compactness_s ** 2))

            self.labels = np.argmin(self.distances, axis=2)

            # Обновление центров кластеров
            for c in range(0, self.n_clusters):
                mask = (self.labels == c)
                pixels_count = np.sum(mask)

                if pixels_count > 0:
                    relevant_pixels = self.image[mask]
                    sums_color = relevant_pixels.sum(axis=0)
                    coords_sum = np.argwhere(mask).sum(axis=0)

                    self.centers[c, 0:3] = sums_color / pixels_count
                    self.centers[c, 3] = coords_sum[0] / pixels_count
                    self.centers[c, 4] = coords_sum[1] / pixels_count

        self.cluster_id = 0
        self.probs = np.float32((self.labels[:, :, np.newaxis] == self.clusters))
        return self.labels

    def generate_tpm(self, n_iters, LCA_iters, compactness_c=10, compactness_s=10):
        tpm = np.zeros_like(self.probs)
        for iter in range(n_iters):
            print(f"TPM Iteration: {iter}")
            self.image = np.clip(random_noise(self.original_image, mode="salt", amount=0.05) * 255, 0 , 255).astype(np.uint8)
            t1 = time()
            self.generate_clusters(LCA_iters, compactness_c, compactness_s)
            print(f'Timer: {(time() - t1) * 1000}')
            tpm += self.probs
        tpm /= n_iters

        probs = tpm.transpose(2, 0, 1)
        unary = unary_from_softmax(probs)
        unary = np.ascontiguousarray(unary)

        h, w = probs.shape[1], probs.shape[2]
        n_labels = probs.shape[0]
        d = dcrf.DenseCRF2D(w, h, n_labels)
        d.setUnaryEnergy(unary)

        d.addPairwiseBilateral(sxy=(20, 20), srgb=(5, 5, 5), rgbim=self.original_image, compat=3)
        d.addPairwiseGaussian(sxy=(3, 3), compat=3)

        Q = d.inference(5)
        self.labels = np.argmax(Q, axis=0).reshape((h, w))
        # self.labels = np.argmax(tpm, axis=2)
        return self.labels

if __name__ == "__main__":
    image = cv2.imread("images/Misc_2.png")
    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)

    detector = LCA(image_lab, 9)
    labels = detector.generate_tpm(10, 10, 10, 200)
    labels = np.clip(np.float32(labels) / detector.n_clusters * 255, 0, 255).astype(np.uint8)
    cv2.imwrite('result.bmp', labels)
    cv2.imshow('result', labels)
    cv2.waitKey(0)