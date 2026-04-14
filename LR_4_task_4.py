import json
import numpy as np
from sklearn import covariance, cluster

input_file = 'company_symbol_mapping.json'
try:
    with open(input_file, 'r') as f:
        company_symbols_map = json.loads(f.read())
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()
symbols, names = np.array(list(company_symbols_map.items())).T
print("Генерація симульованих котирувань акцій...")
np.random.seed(42)  # Для відтворюваності результатів
num_companies = len(symbols)
num_days = 200
quotes_diff = np.random.randn(num_companies, num_days)
num_sectors = 7
for i in range(num_sectors):
    sector_trend = np.random.randn(1, num_days) * 2.5
    quotes_diff[i::num_sectors] += sector_trend
X = quotes_diff.copy().T
X = X / X.std(axis=0)
edge_model = covariance.GraphicalLassoCV(cv=3)
print("Навчання моделі коваріації...")
with np.errstate(invalid='ignore'):
    edge_model.fit(X)
print("Виконання кластеризації Affinity Propagation...")
_, labels = cluster.affinity_propagation(edge_model.covariance_)
num_labels = labels.max()
print("\n=== Результати кластеризації учасників фондового ринку ===")
for i in range(num_labels + 1):
    cluster_names = names[labels == i]
    if len(cluster_names) > 0:
        print(f"Кластер {i+1} ==> {', '.join(cluster_names)}")
print("\n(Дані згенеровано симулятором через недоступність Yahoo Finance API)")