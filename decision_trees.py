import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Загружаем данные из первого скрипта
df = pd.read_csv('prepared_data.csv')
print(f"Загружено наблюдений: {len(df)}")

X_full = df[['Point_X', 'Point_Y']].values
y_full = df['CDFWRegion'].values

print(f"Уникальные регионы: {sorted(np.unique(y_full))}")
print(f"Распределение по регионам:\n{pd.Series(y_full).value_counts().sort_index()}")

# ========== ДЕРЕВО 1: без ограничений ==========
tree1 = DecisionTreeClassifier(criterion='gini', random_state=42)
tree1.fit(X_full, y_full)
y_pred1 = tree1.predict(X_full)
acc1 = accuracy_score(y_full, y_pred1)
print(f"\nДерево 1: глубина={tree1.get_depth()}, "
      f"листья={tree1.get_n_leaves()}, accuracy={acc1:.4f}")

# ========== ДЕРЕВО 2: только Point_Y, max_depth=4 ==========
tree2 = DecisionTreeClassifier(criterion='gini', max_depth=4, 
                               random_state=42)
tree2.fit(X_full[:, 1].reshape(-1, 1), y_full)
y_pred2 = tree2.predict(X_full[:, 1].reshape(-1, 1))
acc2 = accuracy_score(y_full, y_pred2)
print(f"Дерево 2: глубина={tree2.get_depth()}, "
      f"листья={tree2.get_n_leaves()}, accuracy={acc2:.4f}")

# ========== ДЕРЕВО 3: оба предиктора, max_depth=3, min_leaf=5 ==========
tree3 = DecisionTreeClassifier(criterion='gini', max_depth=3, 
                               min_samples_leaf=5, random_state=42)
tree3.fit(X_full, y_full)
y_pred3 = tree3.predict(X_full)
acc3 = accuracy_score(y_full, y_pred3)
print(f"Дерево 3: глубина={tree3.get_depth()}, "
      f"листья={tree3.get_n_leaves()}, accuracy={acc3:.4f}")

# Таблицы классификации
print("\n=== Матрица классификации: Дерево 1 ===")
print(confusion_matrix(y_full, y_pred1))
print(classification_report(y_full, y_pred1, zero_division=0))

print("\n=== Матрица классификации: Дерево 2 ===")
print(confusion_matrix(y_full, y_pred2))
print(classification_report(y_full, y_pred2, zero_division=0))

print("\n=== Матрица классификации: Дерево 3 ===")
print(confusion_matrix(y_full, y_pred3))
print(classification_report(y_full, y_pred3, zero_division=0))

# Выбираем лучшее дерево
accs = {'Tree 1': acc1, 'Tree 2': acc2, 'Tree 3': acc3}
best_tree_name = max(accs, key=accs.get)
print(f"\nЛучшее дерево: {best_tree_name} с accuracy = {accs[best_tree_name]:.4f}")

# ========== ВИЗУАЛИЗАЦИЯ ДЕРЕВА 3 ==========
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(tree3, 
          feature_names=['Point_X (Долгота)', 'Point_Y (Широта)'],
          class_names=[f'Region {i}' for i in sorted(df['CDFWRegion'].unique())],
          filled=True, rounded=True, fontsize=10, ax=ax)
plt.title('Дерево классификации (CRT, max_depth=3, min_leaf=5)', fontsize=14)
plt.tight_layout()
plt.savefig('tree_best.png', dpi=150, bbox_inches='tight')
plt.show()

# Текстовое представление
print("\n=== Текстовое представление Дерева 3 ===")
print(export_text(tree3, feature_names=['Point_X', 'Point_Y']))

# Визуализация: scatter plot по регионам
fig, ax = plt.subplots(figsize=(10, 7))
for r in sorted(df['CDFWRegion'].unique()):
    mask = df['CDFWRegion'] == r
    ax.scatter(df.loc[mask, 'Point_X'], df.loc[mask, 'Point_Y'],
               label=f'Region {r}', s=50, alpha=0.7)
ax.set_xlabel('Point_X (Долгота)')
ax.set_ylabel('Point_Y (Широта)')
ax.set_title('Объекты по регионам CDFW')
ax.legend()
plt.tight_layout()
plt.savefig('scatter_regions.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nГрафики сохранены: 'tree_best.png', 'scatter_regions.png'")