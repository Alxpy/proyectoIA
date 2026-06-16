# -*- coding: utf-8 -*-
"""
=============================================================
 RUN ONLY THE PREDICTION AGENT (EJECUTAR SOLO EL AGENTE)
=============================================================
Este script carga los modelos y el preprocesamiento ya entrenados
y ejecuta directamente el Agente Inteligente de Predicción.
Evita volver a entrenar los modelos o procesar el dataset.
"""

import os
import sys
import joblib

# Aseguramos que el directorio actual esté en el path de Python
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from main import agente_prediccion
except ImportError as e:
    print("❌ Error al importar desde main.py. Asegúrate de que 'main.py' está en esta misma carpeta.")
    print(f"Detalle: {e}")
    sys.exit(1)

def main():
    # Asegurar rutas absolutas basadas en la ubicación de este script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    scaler_path = os.path.join(base_dir, "resultados", "scaler.pkl")
    idx_sel_path = os.path.join(base_dir, "resultados", "idx_sel.pkl")
    modelo_rna_path = os.path.join(base_dir, "resultados", "modelo_rna.pkl")
    modelo_rf_path = os.path.join(base_dir, "resultados", "modelo_rf.pkl")

    # Verificar que los archivos existan
    missing_files = []
    for path in [scaler_path, idx_sel_path, modelo_rna_path, modelo_rf_path]:
        if not os.path.exists(path):
            missing_files.append(path)

    if missing_files:
        print("❌ No se encontraron los archivos necesarios para ejecutar el agente:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n👉 Primero debes ejecutar 'python main.py' para entrenar los modelos y generar estos archivos.")
        sys.exit(1)

    print("🔄 Cargando configuraciones y modelos entrenados...")
    try:
        scaler = joblib.load(scaler_path)
        idx_sel = joblib.load(idx_sel_path)
        modelo_rna = joblib.load(modelo_rna_path)
        modelo_rf = joblib.load(modelo_rf_path)
    except Exception as e:
        print(f"❌ Error al cargar los archivos .pkl: {e}")
        sys.exit(1)

    # Reconstruimos la estructura esperada por el agente
    resultados = {
        "RNA (MLP)": {"modelo": modelo_rna},
        "RandomForest": {"modelo": modelo_rf}
    }

    # Las 13 variables de entrada originales en el orden correcto
    nombres_vars_completos = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", 
        "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]

    print("✅ Carga completa. Iniciando agente...")
    
    # Ejecutar el agente interactivo
    agente_prediccion(scaler, resultados, nombres_vars_completos, idx_sel)

if __name__ == "__main__":
    main()
