import streamlit as st
import pandas as pd
import joblib
import os

MODELO_PATH = "modelo_fatiga.pkl"

st.title("Predicción de Fatiga")

# Entrenar
if st.button("Entrenar modelo"):
    import train
    st.success("Modelo entrenado")

# Inputs
frecuencia = st.number_input("Frecuencia cardiaca")
potencia = st.number_input("Potencia")
cadencia = st.number_input("Cadencia")
tiempo = st.number_input("Tiempo")
temperatura = st.number_input("Temperatura")
pendiente = st.number_input("Pendiente")
velocidad = st.number_input("Velocidad")

# Predecir
if st.button("Predecir"):

    if not os.path.exists(MODELO_PATH):
        st.error("Primero debes entrenar el modelo")
    else:
        data = joblib.load(MODELO_PATH)

        scaler = data["scaler"]
        modelo_lr = data["modelo_lr"]
        modelo_knn = data["modelo_knn"]
        modelo_tree = data["modelo_tree"]
        metricas = data.get("metricas")

        nuevo = pd.DataFrame([[
            frecuencia, potencia, cadencia,
            tiempo, temperatura, pendiente, velocidad
        ]], columns=[
            "frecuencia_cardiaca", "potencia", "cadencia",
            "tiempo", "temperatura", "pendiente", "velocidad"
        ])

        nuevo_scaled = scaler.transform(nuevo)

        pred_lr = modelo_lr.predict(nuevo_scaled)[0]
        pred_knn = modelo_knn.predict(nuevo_scaled)[0]
        pred_tree = modelo_tree.predict(nuevo)[0]

        st.subheader("Predicciones")
        st.write("Regresión Lineal:", round(pred_lr, 2))
        st.write("KNN:", round(pred_knn, 2))
        st.write("Árbol de Decisión:", round(pred_tree, 2))

        # MÉTRICAS
        if metricas:
            st.subheader("Evaluación")

            st.write("### Regresión Lineal")
            st.write(metricas["lr"])

            st.write("### KNN")
            st.write(metricas["knn"])

            st.write("### Árbol de Decisión")
            st.write(metricas["tree"])

            modelos_mse = {
                "Regresión Lineal": metricas["lr"]["mse"],
                "KNN": metricas["knn"]["mse"],
                "Árbol de Decisión": metricas["tree"]["mse"]
            }

            mejor_modelo = min(modelos_mse, key=modelos_mse.get)
            mejor_mse = modelos_mse[mejor_modelo]

            st.subheader("Mejor modelo")
            st.success(f"El mejor modelo es: {mejor_modelo} (MSE = {round(mejor_mse, 2)})")