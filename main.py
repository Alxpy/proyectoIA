"""
=============================================================
 SOFTWARE DE PREDICCIÓN CON MACHINE LEARNING
 Dataset: Heart Disease
 Autor: generado para Milton
 Versión: 3.1 — Correcciones aplicadas
=============================================================
Correcciones respecto a v3.0:
  [C1]  agente_prediccion: se aplica idx_sel tras escalar (bug fatal de dimensión)
  [C2]  AG: cross_val_score usa StratifiedKFold en lugar de cv=3 entero
  [C3]  mejor_modelo global elegido por acc_promedio, no por mejor corrida individual
  [C4]  Variable 'antes' eliminada (código muerto, x2)
  [C5]  mask_out usa .to_numpy() para evitar warnings de alineación en pandas
  [C6]  Verificación de existencia del CSV con mensaje descriptivo
  [C7]  KNN: nota informativa sobre std=0 por determinismo
  [C8]  idx_sel e nombres_sel propagados correctamente al agente

Dependencias:
    pip install pandas scikit-learn imbalanced-learn deap joblib matplotlib seaborn openpyxl
"""

import os, json, random, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, roc_curve, auc
)

warnings.filterwarnings("ignore")
os.makedirs("resultados", exist_ok=True)

# Descripción de columnas del Heart Disease Dataset
DESCRIPCION_VARS = {
    "age":      "Edad del paciente (años)",
    "sex":      "Sexo (1=Masculino, 0=Femenino)",
    "cp":       "Tipo de dolor en el pecho (0-3)",
    "trestbps": "Presión arterial en reposo (mm Hg)",
    "chol":     "Colesterol sérico (mg/dl)",
    "fbs":      "Glucemia en ayunas >120 mg/dl (1=Sí, 0=No)",
    "restecg":  "Resultados electrocardiográficos en reposo (0-2)",
    "thalach":  "Frecuencia cardíaca máxima alcanzada",
    "exang":    "Angina inducida por ejercicio (1=Sí, 0=No)",
    "oldpeak":  "Depresión ST inducida por ejercicio",
    "slope":    "Pendiente del segmento ST de ejercicio pico (0-2)",
    "ca":       "Número de vasos principales coloreados (0-3)",
    "thal":     "Talasemia (1=Normal, 2=Defecto fijo, 3=Defecto reversible)",
    "target":   "Diagnóstico (1=Enfermedad cardíaca, 0=Sin enfermedad)",
}


# ═══════════════════════════════════════════════════════════════
# 1. GESTIÓN DEL DATASET
# ═══════════════════════════════════════════════════════════════
def cargar_datos(ruta_csv="heart.csv"):
    print("\n" + "="*60)
    print("1. GESTIÓN DEL DATASET")
    print("="*60)

    # [C6] Verificación de existencia del CSV con mensaje descriptivo
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(
            f"\n  ✖ No se encontró el archivo '{ruta_csv}'.\n"
            f"    Asegúrate de que el dataset Heart Disease esté en la misma\n"
            f"    carpeta que este script con el nombre 'heart.csv'.\n"
            f"    Puedes descargarlo de: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset"
        )

    df = pd.read_csv(ruta_csv)

    print(f"\n▶ Registros (filas)  : {df.shape[0]}")
    print(f"▶ Variables (columnas): {df.shape[1]}")

    print("\n▶ Descripción de variables:")
    print(f"  {'Variable':<12} {'Tipo':<10} {'Descripción'}")
    print("  " + "-"*65)
    for col in df.columns:
        desc = DESCRIPCION_VARS.get(col, "—")
        print(f"  {col:<12} {str(df[col].dtype):<10} {desc}")

    print("\n▶ Estadísticas descriptivas básicas:")
    print(df.describe().round(2).to_string())

    columna_objetivo = "target"
    X = df.drop(columns=[columna_objetivo])
    y = df[columna_objetivo]

    print(f"\n▶ Distribución de clases:")
    vc = y.value_counts()
    for clase, cnt in vc.items():
        etq = "Con enfermedad" if clase == 1 else "Sin enfermedad"
        print(f"  Clase {clase} ({etq}): {cnt} registros ({cnt/len(y)*100:.1f}%)")

    print(f"\n▶ Variables de entrada ({len(X.columns)}): {list(X.columns)}")

    return df, X, y


# ═══════════════════════════════════════════════════════════════
# 2. PREPROCESAMIENTO
# ═══════════════════════════════════════════════════════════════
def preprocesar(X, y):
    print("\n" + "="*60)
    print("2. PREPROCESAMIENTO")
    print("="*60)

    # 2.1 Duplicados
    # [C4] Eliminada variable 'antes' que se declaraba pero nunca se usaba
    mask_dup = X.duplicated()
    n_dup = mask_dup.sum()
    print(f"\n▶ Registros duplicados detectados: {n_dup}")
    if n_dup > 0:
        X = X[~mask_dup].reset_index(drop=True)
        y = y[~mask_dup].reset_index(drop=True)
        print(f"  → Eliminados. Registros restantes: {X.shape[0]}")

    # 2.2 Valores nulos
    nulos_por_col = X.isnull().sum()
    total_nulos = nulos_por_col.sum()
    print(f"▶ Valores nulos detectados: {total_nulos}")
    if total_nulos > 0:
        print(f"  Por columna:\n{nulos_por_col[nulos_por_col > 0]}")
        imputer = SimpleImputer(strategy="median")
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
        print("  → Tratados con imputación por mediana.")
    else:
        print("  → No se requiere tratamiento.")

    # 2.3 Outliers (IQR)
    # [C4] Eliminada segunda variable 'antes' que tampoco se usaba
    # [C5] Uso de .to_numpy() para evitar warnings de alineación de índices en pandas moderno
    columnas_numericas = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    Q1 = X[columnas_numericas].quantile(0.25)
    Q3 = X[columnas_numericas].quantile(0.75)
    IQR = Q3 - Q1
    mask_out = ~((X[columnas_numericas] < (Q1 - 1.5 * IQR)) | (X[columnas_numericas] > (Q3 + 1.5 * IQR))).any(axis=1)
    n_out = (~mask_out).sum()
    print(f"▶ Outliers detectados (método IQR): {n_out} filas afectadas")
    mask_out_np = mask_out.to_numpy()
    X = X[mask_out_np].reset_index(drop=True)
    y = y[mask_out_np].reset_index(drop=True)
    print(f"  → Eliminados. Registros restantes: {X.shape[0]}")

    # 2.4 Estandarización
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("▶ Normalización: StandardScaler aplicado (media=0, std=1).")

    # 2.5 Balance de clases
    conteo = y.value_counts()
    ratio = conteo.min() / conteo.max()
    print(f"▶ Ratio de clases (min/max): {ratio:.2f}")
    if ratio < 0.6:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_scaled, y = smote.fit_resample(X_scaled, y)
        print(f"  → SMOTE aplicado. Nuevo tamaño: {X_scaled.shape[0]}")
    else:
        print("  → Clases balanceadas. No se aplica SMOTE.")

    # 2.6 Guardar dataset preprocesado
    df_prep = pd.DataFrame(X_scaled, columns=X.columns)
    df_prep["target"] = np.asarray(y)
    df_prep.to_csv("resultados/dataset_preprocesado.csv", index=False)
    print("▶ Dataset preprocesado guardado → resultados/dataset_preprocesado.csv")

    return X_scaled, y, scaler, list(X.columns)


# ═══════════════════════════════════════════════════════════════
# 3. ANÁLISIS EXPLORATORIO (EDA)
# ═══════════════════════════════════════════════════════════════
def analisis_exploratorio(df):
    """
    Trabaja sobre el DataFrame original (sin preprocesar) para mostrar
    la distribución real de los datos antes de cualquier transformación.
    Los títulos de los gráficos lo indican explícitamente.
    """
    print("\n" + "="*60)
    print("3. ANÁLISIS EXPLORATORIO (datos originales)")
    print("="*60)

    vars_num = df.select_dtypes(include=[np.number]).columns.tolist()

    # 3.1 Histogramas de todas las variables
    n_cols = 4
    n_rows = int(np.ceil(len(vars_num) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
    axes = axes.flatten()
    for i, col in enumerate(vars_num):
        axes[i].hist(df[col].dropna(), bins=20, color="#2196F3", edgecolor="white", alpha=0.85)
        axes[i].set_title(col, fontsize=10)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Frecuencia")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Histogramas de Variables (datos originales)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("resultados/eda_01_histogramas.png", dpi=150)
    plt.close()
    print("  ✔ Histogramas guardados.")

    # 3.2 Distribución de clases (pie + bar)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    vc = df["target"].value_counts()
    etiquetas = ["Sin enfermedad (0)", "Con enfermedad (1)"]
    ax1.bar(etiquetas, vc.values, color=["steelblue", "tomato"])
    ax1.set_title("Distribución de Clases")
    ax1.set_ylabel("Cantidad")
    ax2.pie(vc.values, labels=etiquetas, autopct="%1.1f%%",
            colors=["steelblue", "tomato"], startangle=90)
    ax2.set_title("Proporción de Clases")
    plt.tight_layout()
    plt.savefig("resultados/eda_02_clases.png", dpi=150)
    plt.close()
    print("  ✔ Distribución de clases guardada.")

    # 3.3 Matriz de correlación
    fig, ax = plt.subplots(figsize=(11, 9))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Mapa de Correlación (datos originales)", fontsize=13)
    plt.tight_layout()
    plt.savefig("resultados/eda_03_correlacion.png", dpi=150)
    plt.close()
    print("  ✔ Mapa de correlación guardado.")

    # 3.4 Análisis estadístico general (boxplots por clase)
    vars_clave = [c for c in vars_num if c != "target"][:6]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(vars_clave):
        data_0 = df[df["target"] == 0][col].dropna()
        data_1 = df[df["target"] == 1][col].dropna()
        axes[i].boxplot([data_0, data_1], tick_labels=["Sin enf.", "Con enf."],
                        patch_artist=True,
                        boxprops=dict(facecolor="lightblue"),
                        medianprops=dict(color="red", linewidth=2))
        axes[i].set_title(col)
    plt.suptitle("Distribución por Clase — Boxplots (datos originales)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("resultados/eda_04_boxplots.png", dpi=150)
    plt.close()
    print("  ✔ Boxplots por clase guardados.")


# ═══════════════════════════════════════════════════════════════
# 4. SELECCIÓN DE CARACTERÍSTICAS (Algoritmo Genético + PCA + LDA)
# ═══════════════════════════════════════════════════════════════
def seleccion_caracteristicas(X_scaled, y, nombres_vars):
    print("\n" + "="*60)
    print("4. SELECCIÓN DE CARACTERÍSTICAS")
    print("="*60)

    # ── 4.1 Algoritmo Genético ──────────────────────────────
    print("\n▶ Algoritmo Genético:")
    from deap import base, creator, tools, algorithms

    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    n_features = X_scaled.shape[1]
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat,
                     creator.Individual, toolbox.attr_bool, n_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # [C2] Uso de StratifiedKFold en lugar de cv=3 entero para garantizar
    #      representación de ambas clases en cada fold, incluso con datasets pequeños
    cv_ag = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    def evaluar(individual):
        cols = [i for i, bit in enumerate(individual) if bit == 1]
        if not cols:
            return 0,
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        score = cross_val_score(clf, X_scaled[:, cols], y,
                                cv=cv_ag, scoring="accuracy").mean()
        return score,

    toolbox.register("evaluate", evaluar)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)

    NGEN = 20
    print(f"  Población: 30 individuos | Generaciones: {NGEN} | Fitness: Accuracy (StratifiedKFold-3)")

    random.seed(42)
    pop = toolbox.population(n=30)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2,
                                   ngen=NGEN, stats=stats, halloffame=hof,
                                   verbose=False)

    mejor = hof[0]
    idx_sel = [i for i, bit in enumerate(mejor) if bit == 1]
    vars_sel = [nombres_vars[i] for i in idx_sel]

    print(f"  Fitness máximo alcanzado: {mejor.fitness.values[0]:.4f}")
    print(f"  Variables seleccionadas ({len(vars_sel)}): {vars_sel}")

    X_gen = X_scaled[:, idx_sel]

    # Gráfico evolución del AG
    gens   = [r["gen"]  for r in log]
    maxfit = [r["max"]  for r in log]
    avgfit = [r["avg"]  for r in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, maxfit, "b-o", markersize=4, label="Fitness Máximo")
    ax.plot(gens, avgfit, "g--", markersize=4, label="Fitness Promedio")
    ax.set_xlabel("Generación"); ax.set_ylabel("Accuracy (CV)")
    ax.set_title("Evolución del Algoritmo Genético")
    ax.legend(); plt.tight_layout()
    plt.savefig("resultados/ag_evolucion.png", dpi=150)
    plt.close()

    # ── 4.2 PCA ────────────────────────────────────────────
    print("\n▶ PCA (95% varianza explicada):")
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_
    print(f"  {X_scaled.shape[1]} variables → {X_pca.shape[1]} componentes")
    print(f"  Varianza explicada por componente:")
    for i, v in enumerate(var_exp):
        print(f"    PC{i+1}: {v*100:.2f}%  (acum: {var_exp[:i+1].sum()*100:.2f}%)")

    # Scree plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, len(var_exp)+1), var_exp*100, color="#2196F3", label="% Varianza")
    ax.plot(range(1, len(var_exp)+1), np.cumsum(var_exp)*100,
            "ro-", markersize=5, label="Acumulado")
    ax.axhline(95, color="gray", linestyle="--", label="95%")
    ax.set_xlabel("Componente Principal"); ax.set_ylabel("Varianza Explicada (%)")
    ax.set_title("Scree Plot — PCA"); ax.legend()
    plt.tight_layout()
    plt.savefig("resultados/pca_scree.png", dpi=150)
    plt.close()

    # Scatter PCA
    if X_pca.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        for clase, color, label in [(0,"steelblue","Sin enf."), (1,"tomato","Con enf.")]:
            m = (np.array(y) == clase)
            ax.scatter(X_pca[m, 0], X_pca[m, 1], c=color, label=label, alpha=0.6, s=20)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_title("Scatter PCA (2 primeras componentes)")
        ax.legend(); plt.tight_layout()
        plt.savefig("resultados/pca_scatter.png", dpi=150)
        plt.close()

    # ── 4.3 LDA ────────────────────────────────────────────
    print("\n▶ LDA:")
    n_lda = min(len(np.unique(y)) - 1, X_scaled.shape[1])
    lda = LinearDiscriminantAnalysis(n_components=n_lda)
    X_lda = lda.fit_transform(X_scaled, y)
    print(f"  {X_scaled.shape[1]} variables → {X_lda.shape[1]} componente(s) LDA")

    # Separación de clases LDA
    fig, ax = plt.subplots(figsize=(7, 4))
    for clase, color, label in [(0,"steelblue","Sin enf."), (1,"tomato","Con enf.")]:
        m = (np.array(y) == clase)
        ax.hist(X_lda[m, 0], bins=30, alpha=0.65, color=color, label=label,
                edgecolor="white")
    ax.set_xlabel("LD1"); ax.set_title("Separación de Clases — LDA")
    ax.legend(); plt.tight_layout()
    plt.savefig("resultados/lda_separacion.png", dpi=150)
    plt.close()

    return X_gen, X_pca, X_lda, pca, lda, idx_sel, vars_sel


# ═══════════════════════════════════════════════════════════════
# 5. MODELOS  (RNA principal + comparación)
# ═══════════════════════════════════════════════════════════════
def construir_mlp():
    """
    Red Neuronal Artificial (RNA) — MLPClassifier
    Arquitectura: Entrada → [128] → [64] → [32] → Salida
    """
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size="auto",
        learning_rate="adaptive",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False,
    )

MODELOS_COMPARACION = {
    "RNA (MLP)":          construir_mlp,
    "RandomForest":       lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM":                lambda: SVC(probability=True, random_state=42),
    "KNN":                lambda: KNeighborsClassifier(n_neighbors=5),
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
}


# ═══════════════════════════════════════════════════════════════
# 6. ENTRENAMIENTO Y EVALUACIÓN (>100 ejecuciones)
# ═══════════════════════════════════════════════════════════════
def entrenar_y_evaluar(X_train, X_test, y_train, y_test, N_RUNS=105):
    """
    Ejecuta cada modelo N_RUNS veces con distintas semillas para obtener
    estadísticas estables de accuracy (promedio, máximo, mínimo).
    Luego hace evaluación completa con métricas y curva ROC sobre la
    mejor semilla.

    Nota [C7]: KNeighborsClassifier es determinista (no tiene random_state),
    por lo que sus 105 ejecuciones producirán resultados idénticos y su
    acc_std será 0. Esto es comportamiento esperado, no un error.
    """
    print("\n" + "="*60)
    print(f"5-6. ENTRENAMIENTO Y EVALUACIÓN ({N_RUNS} ejecuciones por modelo)")
    print("="*60)

    estadisticas = {}   # acc_prom, acc_max, acc_min
    resultados   = {}   # métricas completas (última ejecución / mejor)

    for nombre, factory in MODELOS_COMPARACION.items():
        accs = []
        mejor_modelo = None
        mejor_acc    = -1

        for seed in range(N_RUNS):
            m = factory()
            if hasattr(m, "random_state"):
                m.set_params(random_state=seed)
            m.fit(X_train, y_train)
            acc = accuracy_score(y_test, m.predict(X_test))
            accs.append(acc)
            if acc > mejor_acc:
                mejor_acc    = acc
                mejor_modelo = m

        estadisticas[nombre] = {
            "acc_promedio": float(np.mean(accs)),
            "acc_maximo":   float(np.max(accs)),
            "acc_minimo":   float(np.min(accs)),
            "acc_std":      float(np.std(accs)),
        }

        # Métricas completas sobre el mejor modelo
        y_pred  = mejor_modelo.predict(X_test)
        acc     = accuracy_score(y_test, y_pred)
        cm      = confusion_matrix(y_test, y_pred)
        reporte = classification_report(y_test, y_pred, output_dict=True)
        y_prob  = (mejor_modelo.predict_proba(X_test)[:, 1]
                   if hasattr(mejor_modelo, "predict_proba") else None)

        resultados[nombre] = {
            "accuracy":         acc,
            "confusion_matrix": cm.tolist(),
            "report":           reporte,
            "y_pred":           y_pred,
            "y_prob":           y_prob,
            "modelo":           mejor_modelo,
        }

        e = estadisticas[nombre]
        print(f"\n  [{nombre}]")
        print(f"    Acc promedio : {e['acc_promedio']:.4f}")
        print(f"    Acc máximo   : {e['acc_maximo']:.4f}")
        print(f"    Acc mínimo   : {e['acc_minimo']:.4f}")
        print(f"    Std          : {e['acc_std']:.4f}"
              + (" ← determinista, esperado" if nombre == "KNN" else ""))
        print(f"    {classification_report(y_test, y_pred, zero_division=0)}")

    # [C3] Mejor modelo elegido por acc_promedio (más robusto que la mejor corrida individual)
    mejor_nombre = max(estadisticas, key=lambda k: estadisticas[k]["acc_promedio"])
    print(f"\n▶ Mejor modelo global (por acc_promedio): {mejor_nombre} "
          f"({estadisticas[mejor_nombre]['acc_promedio']:.4f})")

    return resultados, estadisticas, mejor_nombre


# ═══════════════════════════════════════════════════════════════
# 7. RANKING DE VARIABLES
# ═══════════════════════════════════════════════════════════════
def ranking_variables(resultados, nombres_vars, X_train, y_train):
    """
    Calcula el ranking de importancia de variables usando el modelo
    RandomForest. 'nombres_vars' corresponde a las variables seleccionadas
    por el Algoritmo Genético (subconjunto del dataset original).
    """
    print("\n" + "="*60)
    print("7. RANKING DE VARIABLES")
    print("="*60)

    modelo = resultados["RandomForest"]["modelo"]
    if hasattr(modelo, "feature_importances_"):
        importancias = modelo.feature_importances_
    else:
        from sklearn.inspection import permutation_importance
        res_perm = permutation_importance(modelo, X_train, y_train,
                                          n_repeats=10, random_state=42)
        importancias = res_perm.importances_mean

    ranking = np.argsort(importancias)[::-1]
    print("\n  #   Variable               Importancia")
    print("  " + "-"*42)
    for rank, i in enumerate(ranking, 1):
        nombre = nombres_vars[i] if i < len(nombres_vars) else f"var_{i}"
        print(f"  {rank:<3} {nombre:<22} {importancias[i]:.4f}")

    return importancias, ranking


# ═══════════════════════════════════════════════════════════════
# 8. VISUALIZACIÓN COMPLETA
# ═══════════════════════════════════════════════════════════════
def generar_graficas(resultados, estadisticas, importancias, nombres_vars,
                     y_test, mlp_modelo):

    print("\n" + "="*60)
    print("8. VISUALIZACIÓN DE RESULTADOS")
    print("="*60)

    # ── Matrices de confusión (todos los modelos) ─────────────
    cmaps = ["Blues", "Greens", "Oranges", "Purples", "Reds"]
    for (nombre, r), cmap in zip(resultados.items(), cmaps):
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(
            confusion_matrix=np.array(r["confusion_matrix"]),
            display_labels=["Sin enf.", "Con enf."]
        ).plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(f"Matriz de Confusión — {nombre}")
        plt.tight_layout()
        nombre_safe = nombre.replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(f"resultados/cm_{nombre_safe}.png", dpi=150)
        plt.close()
    print("  ✔ Matrices de confusión guardadas.")

    # ── Curvas ROC ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    colores_roc = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#E91E63"]
    for (nombre, r), col in zip(resultados.items(), colores_roc):
        if r["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=col, lw=2,
                    label=f"{nombre} (AUC={roc_auc:.3f})")
    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_xlabel("Tasa de Falsos Positivos")
    ax.set_ylabel("Tasa de Verdaderos Positivos")
    ax.set_title("Curvas ROC — Comparación de Modelos")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("resultados/roc_curves.png", dpi=150)
    plt.close()
    print("  ✔ Curvas ROC guardadas.")

    # ── Comparación accuracy (promedio ± std) ─────────────────
    nombres   = list(estadisticas.keys())
    promedios = [estadisticas[n]["acc_promedio"] for n in nombres]
    stds      = [estadisticas[n]["acc_std"]      for n in nombres]
    maxs      = [estadisticas[n]["acc_maximo"]   for n in nombres]
    mins      = [estadisticas[n]["acc_minimo"]   for n in nombres]

    x = np.arange(len(nombres))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(x, promedios, yerr=stds, capsize=5,
                  color=colores_roc[:len(nombres)], alpha=0.85)
    ax.scatter(x, maxs, marker="^", color="black", zorder=5, label="Máximo")
    ax.scatter(x, mins, marker="v", color="gray",  zorder=5, label="Mínimo")
    ax.set_xticks(x); ax.set_xticklabels(nombres, rotation=15, ha="right")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Comparación de Modelos — Accuracy (promedio ± std, 105 ejecuciones)")
    ax.legend()
    for bar, val in zip(bars, promedios):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005 + max(stds) * 0.5,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("resultados/comparacion_modelos.png", dpi=150)
    plt.close()
    print("  ✔ Comparación de modelos guardada.")

    # ── Ranking de importancia de variables ───────────────────
    ranking = np.argsort(importancias)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    cols_grad = plt.cm.RdYlGn(importancias[ranking] / importancias.max())
    ax.barh([nombres_vars[i] for i in ranking[::-1]],
            importancias[ranking[::-1]], color=cols_grad[::-1])
    ax.set_title("Ranking de Importancia de Variables (RandomForest)")
    ax.set_xlabel("Importancia")
    plt.tight_layout()
    plt.savefig("resultados/ranking_variables.png", dpi=150)
    plt.close()
    print("  ✔ Ranking de variables guardado.")

    # ── Curva de pérdida RNA ──────────────────────────────────
    if mlp_modelo is not None and hasattr(mlp_modelo, "loss_curve_"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(mlp_modelo.loss_curve_, color="#E91E63", lw=2, label="Train loss")
        val_scores = getattr(mlp_modelo, "validation_scores_", None)
        if val_scores is not None:
            ax2 = ax.twinx()
            ax2.plot(val_scores, color="#9C27B0",
                     lw=2, linestyle="--", label="Val accuracy")
            ax2.set_ylabel("Validation Accuracy", color="#9C27B0")
            ax2.legend(loc="lower right")
        ax.set_xlabel("Época"); ax.set_ylabel("Loss", color="#E91E63")
        ax.set_title("Curva de Entrenamiento — RNA (MLP)")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig("resultados/rna_loss_curve.png", dpi=150)
        plt.close()
        print("  ✔ Curva de pérdida RNA guardada.")
    else:
        print("  ℹ Curva de pérdida RNA no disponible (modelo sin loss_curve_).")

    print(f"\n  Todas las gráficas → carpeta 'resultados/'")


# ═══════════════════════════════════════════════════════════════
# 9. EXPORTAR RESULTADOS (JSON + TXT + Excel)
# ═══════════════════════════════════════════════════════════════
def exportar_resultados(resultados, estadisticas, vars_sel,
                        importancias, nombres_vars, mejor_nombre):
    print("\n" + "="*60)
    print("9. GENERACIÓN DE RESULTADOS")
    print("="*60)

    ranking = np.argsort(importancias)[::-1]

    # ── JSON ─────────────────────────────────────────────────
    datos_json = {
        "mejor_modelo": mejor_nombre,
        "criterio_seleccion": "acc_promedio (105 ejecuciones)",
        "variables_seleccionadas_AG": vars_sel,
        "estadisticas_105_ejecuciones": {
            n: {k: round(v, 6) for k, v in e.items()}
            for n, e in estadisticas.items()
        },
        "metricas_mejor_corrida": {},
        "ranking_importancia": [
            {"variable": nombres_vars[i], "importancia": round(float(importancias[i]), 6)}
            for i in ranking
        ],
    }
    for nombre, r in resultados.items():
        datos_json["metricas_mejor_corrida"][nombre] = {
            "accuracy":         round(r["accuracy"], 6),
            "confusion_matrix": r["confusion_matrix"],
            "precision_macro":  round(r["report"]["macro avg"]["precision"], 6),
            "recall_macro":     round(r["report"]["macro avg"]["recall"], 6),
            "f1_macro":         round(r["report"]["macro avg"]["f1-score"], 6),
        }
    with open("resultados/metricas.json", "w", encoding="utf-8") as f:
        json.dump(datos_json, f, indent=4, ensure_ascii=False)
    print("  ✔ metricas.json")

    # ── TXT ──────────────────────────────────────────────────
    with open("resultados/reporte.txt", "w", encoding="utf-8") as f:
        f.write("REPORTE DE RESULTADOS — PREDICCIÓN CARDÍACA\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Mejor modelo: {mejor_nombre} (criterio: acc_promedio)\n")
        f.write(f"Variables seleccionadas por AG: {', '.join(vars_sel)}\n\n")
        f.write("─── Estadísticas (105 ejecuciones) ───\n")
        f.write(f"  {'Modelo':<22} {'Prom':>7} {'Máx':>7} {'Mín':>7} {'Std':>7}\n")
        f.write("  " + "-"*50 + "\n")
        for n, e in estadisticas.items():
            f.write(f"  {n:<22} {e['acc_promedio']:>7.4f} {e['acc_maximo']:>7.4f} "
                    f"{e['acc_minimo']:>7.4f} {e['acc_std']:>7.4f}\n")
        f.write("\n─── Métricas completas (mejor corrida) ───\n")
        for nombre, r in resultados.items():
            rp = r["report"]
            f.write(f"\n[{nombre}]\n")
            f.write(f"  Accuracy  : {r['accuracy']:.4f}\n")
            f.write(f"  Precision : {rp['macro avg']['precision']:.4f}\n")
            f.write(f"  Recall    : {rp['macro avg']['recall']:.4f}\n")
            f.write(f"  F1-Score  : {rp['macro avg']['f1-score']:.4f}\n")
        f.write("\n─── Ranking de Importancia de Variables ───\n")
        for i in ranking:
            f.write(f"  {nombres_vars[i]:<22} {importancias[i]:.6f}\n")
    print("  ✔ reporte.txt")

    # ── Excel ─────────────────────────────────────────────────
    try:
        with pd.ExcelWriter("resultados/resultados.xlsx", engine="openpyxl") as writer:
            # Hoja 1: estadísticas de ejecuciones
            rows_est = []
            for n, e in estadisticas.items():
                rows_est.append({"Modelo": n, **{k: round(v, 4) for k, v in e.items()}})
            pd.DataFrame(rows_est).to_excel(writer, sheet_name="Estadisticas_105runs",
                                            index=False)

            # Hoja 2: métricas completas
            rows_met = []
            for nombre, r in resultados.items():
                rp = r["report"]
                rows_met.append({
                    "Modelo":    nombre,
                    "Accuracy":  round(r["accuracy"], 4),
                    "Precision": round(rp["macro avg"]["precision"], 4),
                    "Recall":    round(rp["macro avg"]["recall"], 4),
                    "F1-Score":  round(rp["macro avg"]["f1-score"], 4),
                })
            pd.DataFrame(rows_met).to_excel(writer, sheet_name="Metricas", index=False)

            # Hoja 3: ranking de variables
            df_rank = pd.DataFrame([
                {"Posicion": r+1, "Variable": nombres_vars[i],
                 "Importancia": round(float(importancias[i]), 6)}
                for r, i in enumerate(ranking)
            ])
            df_rank.to_excel(writer, sheet_name="Ranking_Variables", index=False)

            # Hoja 4: variables seleccionadas por AG
            pd.DataFrame({"Variable_Seleccionada": vars_sel}).to_excel(
                writer, sheet_name="Variables_AG", index=False)

        print("  ✔ resultados.xlsx (4 hojas)")
    except ImportError:
        print("  ⚠ openpyxl no instalado. Excel no generado. Ejecuta: pip install openpyxl")

    print(f"\n  Mejor modelo encontrado: {mejor_nombre}")
    print(f"  Variables seleccionadas por AG: {vars_sel}")


# ═══════════════════════════════════════════════════════════════
# 10. AGENTE INTELIGENTE DE PREDICCIÓN
# ═══════════════════════════════════════════════════════════════
INFO_MODELO = """
  ┌─────────────────────────────────────────────────────┐
  │           INFORMACIÓN SOBRE EL SISTEMA              │
  ├─────────────────────────────────────────────────────┤
  │ Modelo principal : RNA (MLP)                        │
  │ Arquitectura     : 128 → 64 → 32 neuronas           │
  │ Activación       : ReLU                             │
  │ Optimizador      : Adam                             │
  │ Comparación      : RF, SVM, KNN, Reg. Logística     │
  │ Selección vars   : Algoritmo Genético               │
  │ Reducción dim.   : PCA (95% varianza) + LDA         │
  │ Evaluación       : 105 ejecuciones por modelo       │
  │ Dataset          : Heart Disease (UCI)              │
  │ Salida           : 0=Sin enfermedad / 1=Con enf.    │
  └─────────────────────────────────────────────────────┘
"""

AYUDA_VARS = {
    "age":      "Edad en años (ej: 55)",
    "sex":      "Sexo: 1=Masculino, 0=Femenino",
    "cp":       "Dolor pecho: 0=Típico, 1=Atípico, 2=No anginoso, 3=Asintomático",
    "trestbps": "Presión arterial en reposo mm Hg (ej: 120)",
    "chol":     "Colesterol sérico mg/dl (ej: 200)",
    "fbs":      "Glucemia en ayunas >120 mg/dl: 1=Sí, 0=No",
    "restecg":  "ECG reposo: 0=Normal, 1=Anormalidad ST-T, 2=Hipertrofia",
    "thalach":  "Frecuencia cardíaca máxima (ej: 150)",
    "exang":    "Angina por ejercicio: 1=Sí, 0=No",
    "oldpeak":  "Depresión segmento ST (ej: 1.5)",
    "slope":    "Pendiente ST pico: 0=Ascendente, 1=Plana, 2=Descendente",
    "ca":       "Vasos principales coloreados: 0, 1, 2 o 3",
    "thal":     "Talasemia: 1=Normal, 2=Defecto fijo, 3=Defecto reversible",
}

def agente_prediccion(scaler, resultados, nombres_vars_completos, idx_sel):
    """
    Agente interactivo de predicción.

    Parámetros
    ----------
    scaler               : StandardScaler ajustado sobre TODAS las variables
    resultados           : dict con modelos entrenados
    nombres_vars_completos: lista con TODOS los nombres de variables (antes del AG)
    idx_sel              : índices de las variables seleccionadas por el AG

    [C1] Corrección crítica: el scaler se ajustó sobre todas las variables,
    pero los modelos fueron entrenados sobre el subconjunto idx_sel.
    Ahora se aplica correctamente:
        1. Escalar con todas las variables → dato_scaled (shape: n_total_vars)
        2. Seleccionar columnas idx_sel    → dato_modelo  (shape: n_vars_sel)
        3. Predecir con dato_modelo
    """
    print("\n" + "="*60)
    print("10. AGENTE INTELIGENTE DE PREDICCIÓN")
    print("="*60)

    # [C8] Mostrar qué variables pide el agente (las del dataset completo,
    #      no solo las seleccionadas por el AG, porque el scaler las necesita todas)
    CLASES = {0: "SIN enfermedad cardíaca ✓", 1: "CON enfermedad cardíaca ⚠"}

    print("\nOpciones:")
    print("  [1] Ingresar datos del paciente y predecir")
    print("  [2] Ver información del modelo")
    print("  [3] Ver descripción de variables de entrada")
    print("  [0] Salir del agente")

    while True:
        opcion = input("\n  Selecciona una opción (0-3): ").strip()

        if opcion == "0":
            print("  Saliendo del agente.")
            break

        elif opcion == "2":
            print(INFO_MODELO)

        elif opcion == "3":
            print("\n  Variables de entrada (todas requeridas para escalar):")
            for var in nombres_vars_completos:
                ayuda = AYUDA_VARS.get(var, "Valor numérico")
                print(f"    {var:<12}: {ayuda}")

        elif opcion == "1":
            print("\n  Ingresa los valores del paciente")
            print("  (escribe '?' para ver la descripción de una variable, 'cancelar' para volver)\n")

            valores = []
            cancelado = False
            for var in nombres_vars_completos:
                while True:
                    entrada = input(f"    {var}: ").strip()
                    if entrada.lower() == "cancelar":
                        cancelado = True
                        break
                    if entrada == "?":
                        print(f"      → {AYUDA_VARS.get(var, 'Valor numérico')}")
                        continue
                    try:
                        valores.append(float(entrada))
                        break
                    except ValueError:
                        print("      ⚠ Valor inválido. Ingresa un número (o '?' para ayuda).")
                if cancelado:
                    break

            if cancelado:
                continue

            # [C1] CORRECCIÓN CRÍTICA:
            # Paso 1: escalar usando TODAS las variables (como fue ajustado el scaler)
            dato_orig   = np.array(valores).reshape(1, -1)
            dato_scaled = scaler.transform(dato_orig)

            # Paso 2: seleccionar solo las columnas del AG para la predicción
            dato_modelo = dato_scaled[:, idx_sel]

            print("\n  " + "─"*44)
            print("  RESULTADOS DE LA PREDICCIÓN")
            print("  " + "─"*44)

            todos_pred = []
            for nombre, r in resultados.items():
                m = r["modelo"]
                pred = m.predict(dato_modelo)[0]
                todos_pred.append(pred)
                if hasattr(m, "predict_proba"):
                    prob = m.predict_proba(dato_modelo)[0]
                    print(f"\n  [{nombre}]")
                    print(f"    Predicción : {CLASES[pred]}")
                    print(f"    Confianza  : {prob[pred]*100:.1f}%")
                    print(f"    P(0)={prob[0]*100:.1f}%  P(1)={prob[1]*100:.1f}%")
                else:
                    print(f"\n  [{nombre}]  Predicción: {CLASES[pred]}")

            # Consenso por votación mayoritaria
            voto = int(np.round(np.mean(todos_pred)))
            acuerdo = todos_pred.count(voto)
            print(f"\n  {'─'*44}")
            print(f"  CONSENSO ({acuerdo}/{len(todos_pred)} modelos): {CLASES[voto]}")
            print(f"  {'─'*44}\n")

        else:
            print("  Opción no válida. Ingresa 0, 1, 2 o 3.")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print("\n" + "█"*60)
    print("  SOFTWARE DE PREDICCIÓN CON MACHINE LEARNING")
    print("  Dataset: Heart Disease | Versión 3.1")
    print("  Flujo: Dataset→Preprocesamiento→AG→PCA/LDA→RNA→Evaluación→Predicción")
    print("█"*60)

    # 1. Cargar datos
    df, X, y = cargar_datos("heart.csv")
    # Guardamos los nombres COMPLETOS antes de cualquier transformación
    # para pasarlos al agente (necesarios para el scaler)
    nombres_vars_completos = list(X.columns)

    # 2. Preprocesar
    X_scaled, y_proc, scaler, nombres_vars = preprocesar(X.copy(), y.copy())

    # 3. Análisis exploratorio (sobre datos originales)
    analisis_exploratorio(df)

    # 4. Selección de características + PCA + LDA
    # idx_sel: índices de variables seleccionadas por el AG (sobre nombres_vars)
    X_gen, X_pca, X_lda, pca, lda, idx_sel, vars_sel = seleccion_caracteristicas(
        X_scaled, y_proc, nombres_vars
    )
    nombres_sel = [nombres_vars[i] for i in idx_sel]

    # 5-6. Entrenar y evaluar todos los modelos (105 ejecuciones)
    X_train, X_test, y_train, y_test = train_test_split(
        X_gen, y_proc, test_size=0.2, random_state=42, stratify=y_proc
    )
    resultados, estadisticas, mejor = entrenar_y_evaluar(
        X_train, X_test, y_train, y_test, N_RUNS=105
    )

    # Guardar modelos y scaler
    joblib.dump(resultados["RNA (MLP)"]["modelo"],    "resultados/modelo_rna.pkl")
    joblib.dump(resultados["RandomForest"]["modelo"], "resultados/modelo_rf.pkl")
    joblib.dump(scaler,                               "resultados/scaler.pkl")
    # [C8] Guardar idx_sel para poder reutilizar el agente desde un pkl externo
    joblib.dump(idx_sel,                              "resultados/idx_sel.pkl")
    print("\n  Modelos, scaler e idx_sel guardados en 'resultados/'")

    # 7. Ranking de variables (sobre subconjunto seleccionado por AG)
    importancias, ranking = ranking_variables(resultados, nombres_sel, X_train, y_train)

    # 8. Visualizaciones
    mlp_modelo = resultados["RNA (MLP)"]["modelo"]
    generar_graficas(resultados, estadisticas, importancias, nombres_sel,
                     y_test, mlp_modelo)

    # 9. Exportar resultados
    exportar_resultados(resultados, estadisticas, vars_sel,
                        importancias, nombres_sel, mejor)

    # 10. Agente de predicción
    # [C1][C8] Se pasan nombres_vars (todas las variables post-preprocesamiento)
    # e idx_sel para que el agente escale correctamente y luego filtre columnas
    print("\n" + "="*60)
    resp = input("¿Deseas usar el agente de predicción? (s/n): ").strip().lower()
    if resp == "s":
        agente_prediccion(scaler, resultados, nombres_vars, idx_sel)

    print("\n" + "█"*60)
    print("  PROCESO COMPLETADO")
    print(f"  Mejor modelo: {mejor}")
    print(f"  Variables AG: {vars_sel}")
    print("  Revisa la carpeta 'resultados/'")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()