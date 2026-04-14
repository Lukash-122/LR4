import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
from itertools import cycle

# Завантаження вхідних даних
X = np.loadtxt('data_clustering.txt', delimiter=',')
# Оцінка ширини вікна для Х (bandwidth)
bandwidth_X = estimate_bandwidth(X, quantile=0.1, n_samples=len(X))
# Кластеризація даних методом зсуву середнього
meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)
# Витягування центрів кластерів
cluster_centers = meanshift_model.cluster_centers_
print('\nCenters of clusters:\n', cluster_centers)
# Оцінка кількості кластерів
labels = meanshift_model.labels_
num_clusters = len(np.unique(labels))
print("\nNumber of clusters in input data =", num_clusters)
# Відображення на графіку точок та центрів кластерів
plt.figure(figsize=(8, 6))
# Створюємо цикл маркерів для візуального розрізнення кластерів
markers = cycle('o*xvs')
for i, marker in zip(range(num_clusters), markers):
    color = plt.cm.get_cmap('tab10')(i)
    plt.scatter(X[labels == i, 0], X[labels == i, 1], marker=marker, color=color, alpha=0.6)
    cluster_center = cluster_centers[i]
    plt.plot(cluster_center[0], cluster_center[1], marker='o',
             markerfacecolor=color, markeredgecolor='black',
             markersize=15, label=f'Center {i + 1}')

plt.title('Кластеризація методом зсуву середнього (Mean Shift)')
plt.legend(loc='best')
plt.show()