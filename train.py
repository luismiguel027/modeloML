import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODELO_PATH = "modelo_fatiga.pkl"

data = pd.read_csv("dataset_ciclismo_fatiga.csv")

X = data[["frecuencia_cardiaca", "potencia", "cadencia", "tiempo", "temperatura", "pendiente", "velocidad"]]
y = data["fatiga"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔹 Escalado (solo afecta LR y KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 🔹 1. REGRESIÓN LINEAL
modelo_lr = LinearRegression()
modelo_lr.fit(X_train_scaled, y_train)

y_pred_lr = modelo_lr.predict(X_test_scaled)

mse_lr = mean_squared_error(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

# 🔹 2. KNN (mejor k)
resultados_knn = {}

for k in [3, 5, 7, 9, 11]:
    modelo_knn = KNeighborsRegressor(n_neighbors=k)
    modelo_knn.fit(X_train_scaled, y_train)

    y_pred = modelo_knn.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    resultados_knn[k] = (mse, mae, r2)

mejor_k = min(resultados_knn, key=lambda k: resultados_knn[k][0])
modelo_knn = KNeighborsRegressor(n_neighbors=mejor_k)
modelo_knn.fit(X_train_scaled, y_train)

mse_knn, mae_knn, r2_knn = resultados_knn[mejor_k]

# 🔹 3. ÁRBOL DE DECISIÓN (NO usa scaler)
modelo_tree = DecisionTreeRegressor(max_depth=5)
modelo_tree.fit(X_train, y_train)

y_pred_tree = modelo_tree.predict(X_test)

mse_tree = mean_squared_error(y_test, y_pred_tree)
mae_tree = mean_absolute_error(y_test, y_pred_tree)
r2_tree = r2_score(y_test, y_pred_tree)

# 🔹 Mostrar resultados
print("\nRegresión Lineal:", mse_lr, mae_lr, r2_lr)
print("KNN:", mse_knn, mae_knn, r2_knn)
print("Árbol:", mse_tree, mae_tree, r2_tree)

# 🔹 Guardar TODO
joblib.dump({
    "scaler": scaler,
    "modelo_lr": modelo_lr,
    "modelo_knn": modelo_knn,
    "modelo_tree": modelo_tree,
    "metricas": {
        "lr": {"mse": mse_lr, "mae": mae_lr, "r2": r2_lr},
        "knn": {"mse": mse_knn, "mae": mae_knn, "r2": r2_knn, "k": mejor_k},
        "tree": {"mse": mse_tree, "mae": mae_tree, "r2": r2_tree}
    }
}, MODELO_PATH)

print("\nModelo guardado correctamente.")