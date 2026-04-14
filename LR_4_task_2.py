# Імпортуємо необхідні бібліотеки
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import pairwise_distances_argmin

# Завантажуємо вбудований набір даних Iris
iris = load_iris()
X = iris['data']  # Ознаки (довжина/ширина чашолистків та пелюсток)
y = iris['target']  # Справжні мітки класів (для порівняння, хоча алгоритм їх не бачить)
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=0)
# Навчаємо модель на даних
kmeans.fit(X)
# Прогнозуємо, до якого кластеру належить кожна точка
y_kmeans = kmeans.predict(X)
# Будуємо графік результатів стандартного KMeans
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')
# Виводимо центри знайдених кластерів
centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5)
plt.title('K-Means зі sklearn')


# Функція, що вручну реалізує логіку K-Means
def find_clusters(X, n_clusters, rseed=2):
    # 1. Випадково обираємо початкові центри (беремо n_clusters випадкових точок з даних)
    rng = np.random.RandomState(rseed)
    i = rng.permutation(X.shape[0])[:n_clusters]
    centers = X[i]
    while True:
        # 2. Присвоюємо кожній точці мітку найближчого центру
        labels = pairwise_distances_argmin(X, centers)
        # 3. Обчислюємо нові центри як середнє значення точок у кожному кластері
        new_centers = np.array([X[labels == i].mean(0) for i in range(n_clusters)])
        # 4. Перевіряємо умову зупинки: якщо центри більше не зміщуються - зупиняємось
        if np.all(centers == new_centers):
            break
        centers = new_centers
    return centers, labels


# Викликаємо нашу функцію для 3 кластерів
centers_custom, labels_custom = find_clusters(X, 3, rseed=0)
# Будуємо графік результатів власної функції
plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=labels_custom, s=50, cmap='viridis')
plt.title('Власна функція find_clusters')
plt.tight_layout()
plt.show()