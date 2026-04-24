import pandas as pd
import joblib

MODELO_PATH = "modelo_fatiga.pkl"

try:
    data = joblib.load(MODELO_PATH)
    scaler = data["scaler"]
    modelo_lr = data["modelo_lr"]
    modelo_knn = data["modelo_knn"]
    modelo_tree = data["modelo_tree"]
    print("Modelo cargado correctamente...\n")
except:
    print("Error: ejecuta train.py primero")
    exit()

valores = [
    float(input("Frecuencia cardiaca: ")),
    float(input("Potencia: ")),
    float(input("Cadencia: ")),
    float(input("Tiempo: ")),
    float(input("Temperatura: ")),
    float(input("Pendiente: ")),
    float(input("Velocidad: "))
]

df = pd.DataFrame([valores], columns=[
    "frecuencia_cardiaca", "potencia", "cadencia",
    "tiempo", "temperatura", "pendiente", "velocidad"
])

# Escalado
df_scaled = scaler.transform(df)

# Predicciones
pred_lr = modelo_lr.predict(df_scaled)[0]
pred_knn = modelo_knn.predict(df_scaled)[0]
pred_tree = modelo_tree.predict(df)[0]  # sin escalar

print("\nRegresión Lineal:", round(pred_lr, 2))
print("KNN:", round(pred_knn, 2))
print("Árbol de Decisión:", round(pred_tree, 2))