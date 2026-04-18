import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Импортируем данные
df = pd.read_excel("C:/Users/user/Downloads/breast+cancer+coimbra/dataR2.xlsx")

# Используем только два признака для визуализации и кластеризации
X = df[["Glucose", "Insulin"]].values

# Масштабируем признаки, так как они имеют разные единицы измерения
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-means++ при k = 2
model_pp = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
labels_pp = model_pp.fit_predict(X_scaled)

print("Метки кластеров:", labels_pp)
print("Центры кластеров в стандартизованном виде:")
print(model_pp.cluster_centers_)
print("Центры кластеров в исходных единицах:")
print(scaler.inverse_transform(model_pp.cluster_centers_))
print("Inertia:", model_pp.inertia_)
print("Silhouette:", silhouette_score(X_scaled, labels_pp))

# Сравнение с обычной случайной инициализацией
model_random = KMeans(n_clusters=2, init="random", n_init=10, random_state=42)
labels_random = model_random.fit_predict(X_scaled)

print("Inertia (random):", model_random.inertia_)
print("Silhouette (random):", silhouette_score(X_scaled, labels_random))

# Исследование при разных значениях k
for k in [2, 3, 4, 5]:
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)
    print(f"k = {k}")
    print("Inertia:", model.inertia_)
    print("Silhouette:", silhouette_score(X_scaled, labels))
    print("Размеры кластеров:", np.bincount(labels))
    print()

# Сравнение с исходными классами
cross_table = pd.crosstab(
    df["Classification"],
    labels_pp,
    rownames=["Actual class"],
    colnames=["Cluster"],
    margins=True,
)
print(cross_table)

# Визуализация исходных классов
plt.figure(figsize=(7, 5))
colors_true = ["blue" if c == 1 else "red" for c in df["Classification"]]
plt.scatter(df["Glucose"], df["Insulin"], c=colors_true, s=35)
plt.xlabel("Glucose")
plt.ylabel("Insulin")
plt.title("Исходные данные по столбцу Classification")
plt.grid()
plt.show()

# Визуализация кластеров при k = 2
plt.figure(figsize=(7, 5))
colors_cluster = ["blue" if c == 0 else "orange" for c in labels_pp]
plt.scatter(df["Glucose"], df["Insulin"], c=colors_cluster, s=35)
centers = scaler.inverse_transform(model_pp.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], marker="X", s=200, c="green")
plt.xlabel("Glucose")
plt.ylabel("Insulin")
plt.title("Результат K-means++ при k = 2")
plt.grid()
plt.show()

# Визуализация кластеров при k = 4
model_k4 = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
labels_k4 = model_k4.fit_predict(X_scaled)

palette = ["blue", "red", "orange", "green"]
point_colors = [palette[label] for label in labels_k4]

plt.figure(figsize=(7, 5))
plt.scatter(df["Glucose"], df["Insulin"], c=point_colors, s=35)
plt.xlabel("Glucose")
plt.ylabel("Insulin")
plt.title("Результат K-means++ при k = 4")
plt.grid()
plt.show()
