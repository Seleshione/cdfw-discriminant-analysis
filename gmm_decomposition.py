import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

# ========== ЗАГРУЗКА ДАННЫХ ==========
data5 = pd.read_excel('Задача_5_для МР_2.xlsx', header=None)
values = data5[0].dropna().values

X5 = values.reshape(-1, 1)
print(f"Число наблюдений: {len(X5)}")
print(f"Наблюдение №9 (индекс 8): {X5[8, 0]}")

# ========== ПОДБОР ЧИСЛА КОМПОНЕНТ ПО BIC ==========
n_components_range = range(1, 11)
bic_values = []
aic_values = []

for n in n_components_range:
    gmm = GaussianMixture(n_components=n, covariance_type='full',
                           random_state=42, n_init=5)
    gmm.fit(X5)
    bic_values.append(gmm.bic(X5))
    aic_values.append(gmm.aic(X5))

best_n = n_components_range[np.argmin(bic_values)]
print(f"\nОптимальное число компонент по BIC: {best_n}")

# График BIC
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(n_components_range), bic_values, 'bo-', label='BIC')
ax.plot(list(n_components_range), aic_values, 'rs--', label='AIC')
ax.set_xlabel('Число компонент')
ax.set_ylabel('Значение критерия')
ax.set_title('Выбор числа компонент смеси')
ax.legend()
ax.set_xticks(list(n_components_range))
plt.tight_layout()
plt.savefig('bic_plot.png', dpi=150, bbox_inches='tight')
plt.show()

# ========== ФИНАЛЬНАЯ МОДЕЛЬ ==========
gmm_best = GaussianMixture(n_components=best_n, covariance_type='full',
                            random_state=42, n_init=10)
gmm_best.fit(X5)

print(f"\n=== ПАРАМЕТРЫ СМЕСИ ({best_n} компонент) ===")
for i in range(best_n):
    mu = gmm_best.means_[i, 0]
    sigma = np.sqrt(gmm_best.covariances_[i, 0, 0])
    weight = gmm_best.weights_[i]
    print(f"Компонента {i+1}: mu={mu:.2f}, sigma={sigma:.2f}, weight={weight:.4f}")

# ========== ВИЗУАЛИЗАЦИЯ ==========
fig, ax = plt.subplots(figsize=(12, 6))

ax.hist(X5, bins=50, density=True, alpha=0.5, color='gray',
        edgecolor='black', label='Данные')

x_plot = np.linspace(X5.min() - 10, X5.max() + 10, 1000)
total_pdf = np.zeros_like(x_plot)

colors = ['blue', 'red', 'green', 'orange', 'purple',
          'brown', 'pink', 'cyan', 'magenta', 'yellow']

for i in range(best_n):
    mu = gmm_best.means_[i, 0]
    sigma = np.sqrt(gmm_best.covariances_[i, 0, 0])
    weight = gmm_best.weights_[i]
    component_pdf = weight * norm.pdf(x_plot, mu, sigma)
    total_pdf += component_pdf
    ax.plot(x_plot, component_pdf, color=colors[i % len(colors)],
            linewidth=2, linestyle='--',
            label=f'Комп. {i+1}: $\mu$={mu:.1f}, $\sigma$={sigma:.1f}, $\pi$={weight:.3f}')

ax.plot(x_plot, total_pdf, 'k-', linewidth=2.5, label='Сумма смеси')

# Отметка наблюдения №9
obs9 = X5[8, 0]
ax.axvline(x=obs9, color='red', linewidth=2, linestyle=':',
           label=f'Наблюдение №9 = {obs9}')

ax.set_xlabel('Значение')
ax.set_ylabel('Плотность')
ax.set_title('Декомпозиция смеси распределений')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('gmm_decomposition.png', dpi=150, bbox_inches='tight')
plt.show()

# ========== КЛАССИФИКАЦИЯ НАБЛЮДЕНИЯ №9 ==========
proba_9 = gmm_best.predict_proba(X5[8:9])
predicted_component = gmm_best.predict(X5[8:9])[0]

print(f"\n=== НАБЛЮДЕНИЕ №9 (x = {obs9}) ===")
for i in range(best_n):
    print(f"P(компонента {i+1} | x={obs9}) = {proba_9[0, i]:.6f}")
print(f"Наблюдение №9 отнесено к компоненте {predicted_component + 1}")

print("\nГрафики сохранены: 'bic_plot.png', 'gmm_decomposition.png'")
