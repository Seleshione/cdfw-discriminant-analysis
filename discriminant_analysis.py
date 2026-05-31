import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix
from scipy.spatial.distance import mahalanobis
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ========== 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ ==========
# Данные 2011
data_2011 = {
    'PAD_ID': [719058,707666,713866,705962,705959,720523,737254,718713,
               704280,704291,757955,717632,723186,712106,712163,737278,
               716016,737360,707168,735082,737026,706914,723688,706386,
               707374,707387,707061,712350,707001,700068,700044,703864,
               735106,712680,713860,717218,717221,737315,730531,717250,
               706808,706807,705459,735060,718842,718843,707029,707028,
               707086,706954,737367,706980,707315,735661,707320,706034,
               705777,707157,723276,707143,707142,700016,704277,720137,
               720158,730481,720189,735086,735083,735081],
    'Point_X': [-119.308567,-119.273817,-119.305496,-123.0825,
                -123.388472,-122.943668,-122.797173,-122.202533,
                -122.034239,-122.134852,-121.877814,-121.636312,
                -123.086397,-122.914602,-122.911984,-122.47156,
                -122.846419,-122.444434,-123.258108,-121.921078,
                -122.136871,-121.961344,-120.088409,-120.229281,
                -119.705002,-119.825974,-120.568327,-121.065921,
                -120.568327,-121.065921,-120.611882,-121.011373,
                -121.264467,-116.997543,-117.027704,-121.397662,
                -121.415242,-121.251938,-121.159065,-121.228061,
                -117.658259,-117.669854,-122.520421,-122.520996,
                -121.668428,-121.708621,-121.704816,-121.713535,
                -123.36233,-123.702178,-123.474258,-123.689451,
                -122.674253,-122.662678,-122.646284,-118.69924,
                -118.934753,-123.801329,-123.931214,-124.117671,
                -124.123815,-121.988006,-122.034656,-121.968251,
                -121.918953,-121.868404,-121.883213,-121.861063,
                -121.819219,-121.797943],
    'Point_Y': [34.484675,34.512995,34.380729,40.751221,
                40.952949,40.672134,40.662909,40.152813,
                39.962987,40.18711,40.233458,39.247476,
                38.435919,38.4154,38.598542,41.610041,
                41.438155,41.563249,41.864706,40.400176,
                40.572939,37.114595,34.562105,34.473584,
                34.416199,34.425989,35.124671,35.567403,
                35.124671,35.567403,35.195998,38.052258,
                37.988026,33.323231,33.348625,38.728463,
                38.702629,38.896768,38.76415,38.779621,
                33.508552,33.527599,38.552197,38.551686,
                36.385884,36.435872,36.438847,36.444723,
                39.48119,39.846447,39.4316,39.390123,
                38.015971,38.012678,38.013195,34.064735,
                34.045807,40.222883,40.094557,41.858584,
                41.873406,37.569124,39.963079,40.401471,
                40.424114,40.459149,40.395293,40.453451,
                40.384955,40.368598],
    'CDFWRegion': [5,5,5,1,1,1,1,1,1,1,1,2,3,3,3,1,1,1,1,1,
                   1,3,5,5,5,5,4,4,4,4,4,2,2,5,5,2,2,2,2,2,
                   5,5,3,3,4,4,4,4,1,1,1,1,3,3,3,5,5,1,1,1,
                   1,3,1,1,1,1,1,1,1,1]
}

# Данные 2012 (новые PAD_ID, которых нет в 2011)
data_2012_new = {
    'PAD_ID': [707085,712842,700003,706059,712169,705753,705763,
               735110,735119,717236,720308,758577,712089,723603,
               707368,705781,706058,700002,717217,735110],
    'Point_X': [-123.362793,-123.688221,-121.988831,-122.754493,
                -122.938281,-122.169999,-122.24229,-121.167074,
                -121.075717,-121.290476,-121.821427,-124.070849,
                -122.952257,-118.841422,-119.477701,-118.74269,
                -122.75472,-121.996807,-121.392641,-121.167074],
    'Point_Y': [39.479652,39.714834,37.568479,37.995306,
                38.656453,37.447328,37.413355,37.960324,
                38.000264,38.733604,39.025021,40.766451,
                38.421717,34.030613,34.37552,34.03297,
                37.997257,37.565783,38.734469,37.960324],
    'CDFWRegion': [1,1,3,3,3,3,3,2,2,2,2,1,3,5,5,5,3,3,2,2]
}

df_2011 = pd.DataFrame(data_2011)
df_2012_new = pd.DataFrame(data_2012_new)

# Объединение и удаление дубликатов
df = pd.concat([df_2011, df_2012_new], ignore_index=True)
df = df.drop_duplicates(subset='PAD_ID', keep='first')
df = df.reset_index(drop=True)

print(f"Всего наблюдений после объединения: {len(df)}")
print(f"Распределение по регионам:\n{df['CDFWRegion'].value_counts().sort_index()}")

# Бинарная переменная: Group 1 = CDFWRegion 1, Group 0 = остальные
df['Group'] = (df['CDFWRegion'] == 1).astype(int)

X = df[['Point_X', 'Point_Y']].values
y = df['Group'].values

# ========== 2. ВЫДЕЛЕНИЕ ВЫБРОСОВ ==========
def mahal_distances(X, y):
    distances = np.zeros(len(X))
    for g in np.unique(y):
        mask = y == g
        X_g = X[mask]
        mean_g = X_g.mean(axis=0)
        cov_g = np.cov(X_g.T)
        if cov_g.ndim == 0:
            cov_g = np.array([[cov_g]])
        cov_inv = np.linalg.inv(cov_g)
        for i in np.where(mask)[0]:
            distances[i] = mahalanobis(X[i], mean_g, cov_inv)
    return distances

distances = mahal_distances(X, y)
outlier_indices = np.argsort(distances)[-3:]
print(f"\nИндексы выбросов: {outlier_indices}")
for idx in outlier_indices:
    print(f"  Idx {idx}: PAD_ID={df.loc[idx,'PAD_ID']}, "
          f"Region={df.loc[idx,'CDFWRegion']}, "
          f"Group={df.loc[idx,'Group']}, "
          f"Point_X={df.loc[idx,'Point_X']:.4f}, "
          f"Point_Y={df.loc[idx,'Point_Y']:.4f}, "
          f"Mahal={distances[idx]:.4f}")

# Разделение на обучающую выборку и классифицируемые объекты
train_mask = np.ones(len(X), dtype=bool)
train_mask[outlier_indices] = False

X_train = X[train_mask]
y_train = y[train_mask]
X_test = X[~train_mask]
y_test = y[~train_mask]

# ========== 3. ДИСКРИМИНАНТНЫЙ АНАЛИЗ ==========
lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

# 3.1 Коэффициенты дискриминантной функции
w = lda.coef_[0]
w0 = lda.intercept_[0]
print(f"\n=== ДИСКРИМИНАНТНАЯ ФУНКЦИЯ ===")
print(f"D = ({w[0]:.6f}) * Point_X + ({w[1]:.6f}) * Point_Y + ({w0:.6f})")

# 3.2 Стандартизованные коэффициенты
std_X = X_train.std(axis=0)
w_std = w * std_X
print(f"\nСтандартизованные коэффициенты:")
print(f"  Point_X: {w_std[0]:.6f}")
print(f"  Point_Y: {w_std[1]:.6f}")
total_contrib = abs(w_std[0]) + abs(w_std[1])
print(f"  Относительный вклад Point_X: {abs(w_std[0])/total_contrib*100:.1f}%")
print(f"  Относительный вклад Point_Y: {abs(w_std[1])/total_contrib*100:.1f}%")

# 3.3 Значения дискриминантной функции
D_train = lda.transform(X_train)
D_test = lda.transform(X_test)

for g in [0, 1]:
    mean_d = D_train[y_train == g].mean()
    print(f"\nСреднее D для группы {g}: {mean_d:.6f}")

# 3.4 Wilks' Lambda
D_all_train = D_train.ravel()
grand_mean = D_all_train.mean()
ss_between = sum(
    np.sum(y_train == g) * (D_all_train[y_train == g].mean() - grand_mean)**2
    for g in [0, 1]
)
ss_within = sum(
    np.sum((D_all_train[y_train == g] - D_all_train[y_train == g].mean())**2)
    for g in [0, 1]
)
ss_total = ss_between + ss_within
wilks_lambda = ss_within / ss_total

n = len(X_train)
p = 2
k = 2
F_stat = ((1 - wilks_lambda) / wilks_lambda) * ((n - p - 1) / p)
df1 = p
df2 = n - p - 1
p_value = 1 - stats.f.cdf(F_stat, df1, df2)

print(f"\n=== WILKS' LAMBDA ===")
print(f"Wilks' Lambda = {wilks_lambda:.6f}")
print(f"F-statistic = {F_stat:.4f}")
print(f"df1 = {df1}, df2 = {df2}")
print(f"p-value = {p_value:.6e}")

# 3.5 Eigenvalue и каноническая корреляция
eigenvalue = ss_between / ss_within
canonical_corr = np.sqrt(eigenvalue / (1 + eigenvalue))
print(f"\n=== EIGENVALUE ===")
print(f"Eigenvalue = {eigenvalue:.6f}")
print(f"Каноническая корреляция = {canonical_corr:.6f}")
print(f"r^2 = {canonical_corr**2:.6f}")

# 3.6 Классификация выбросов
y_pred_test = lda.predict(X_test)
y_proba_test = lda.predict_proba(X_test)

print(f"\n=== КЛАССИФИКАЦИЯ ВЫБРОСОВ ===")
for i, idx in enumerate(outlier_indices):
    print(f"Объект (idx={idx}): истинная={y_test[i]}, "
          f"предсказанная={y_pred_test[i]}, "
          f"P(Group=0)={y_proba_test[i,0]:.4f}, "
          f"P(Group=1)={y_proba_test[i,1]:.4f}")

# 3.7 Матрица классификации (обучающая выборка)
y_pred_train = lda.predict(X_train)
cm = confusion_matrix(y_train, y_pred_train)
accuracy = np.trace(cm) / cm.sum()
print(f"\n=== МАТРИЦА КЛАССИФИКАЦИИ (обучающая) ===")
print(cm)
print(f"Общая точность: {accuracy*100:.1f}%")
print(classification_report(y_train, y_pred_train, 
                            target_names=['Group 0','Group 1']))

# 3.8 Оценка целесообразности
print(f"\n=== ОЦЕНКА ЦЕЛЕСООБРАЗНОСТИ ===")
if p_value < 0.05:
    print("Критерий Уилкса значим (p < 0.05) => дискриминантный анализ целесообразен.")
else:
    print("Критерий Уилкса НЕ значим => дискриминантный анализ нецелесообразен.")
print(f"Каноническая корреляция = {canonical_corr:.4f}", end="")
if canonical_corr > 0.7:
    print(" (> 0.7 => хорошее качество)")
else:
    print(" (< 0.7 => умеренное качество)")
print(f"Точность классификации = {accuracy*100:.1f}%")

# Сохраняем данные для следующего скрипта
df.to_csv('prepared_data.csv', index=False)
print("\nДанные сохранены в 'prepared_data.csv'")