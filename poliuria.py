import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns

# --- Etapa 1: Definir Parámetros ---

# Proporción de cada perfil en la población total
proporciones_perfil = {
    'Normal (Sin Factores)': 0.81,
    'Adulto Mayor (Solo)': 0.10,
    'Diabetes T2 (Solo)': 0.04,
    'AM y Diabetes T2': 0.05
}

# Prevalencia (prior) de tener Poliuria para cada perfil
prevalencia_poliuria = {
    'Normal (Sin Factores)': 0.020,  # 2.0%
    'Adulto Mayor (Solo)': 0.058,  # 5.8%
    'Diabetes T2 (Solo)': 0.093,  # 9.3%
    'AM y Diabetes T2': 0.234   # 23.4%
}

# Parámetros de Distribución y Umbral
media_normal = 2000
escala_normal = 700
media_poliuria = 3500
escala_poliuria = 700
umbral = 2750.0

# Parámetros de la simulación
n = 1000
np.random.seed(42) # Para reproducibilidad

# --- Etapa 2: Generar la Población y Asignar Condiciones ---

perfiles = list(proporciones_perfil.keys())
proporciones = list(proporciones_perfil.values())
poblacion_perfiles = np.random.choice(perfiles, size=n, p=proporciones)
df = pd.DataFrame({'perfil': poblacion_perfiles})
df['prob_poliuria'] = df['perfil'].map(prevalencia_poliuria)
df['condicion_real'] = np.where(np.random.rand(n) < df['prob_poliuria'], 'Poliuria', 'Normal')
df['volumen_orina_ml'] = np.where(
    df['condicion_real'] == 'Poliuria',
    np.random.normal(loc=media_poliuria, scale=escala_poliuria, size=n),
    np.random.normal(loc=media_normal, scale=escala_normal, size=n)
)

print("--- Muestra del DataFrame Generado ---")
print(df.head())
print("\n--- Conteo de Condiciones Generadas ---")
print(df['condicion_real'].value_counts())

# --- Etapa 3: Visualizar los Datos Generados ---

conteo_perfiles = df['perfil'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(conteo_perfiles, labels=conteo_perfiles.index, autopct='%1.1f%%', startangle=90)
plt.title('Proporción de Perfiles en la Población Simulada (n=1000)')
plt.ylabel('')
plt.show()

plt.figure(figsize=(12, 7))
volumen_normal = df[df['condicion_real'] == 'Normal']['volumen_orina_ml']
volumen_poliuria = df[df['condicion_real'] == 'Poliuria']['volumen_orina_ml']
plt.hist(volumen_normal, bins=40, alpha=0.7, color='blue', label='Muestras Condición Normal')
plt.hist(volumen_poliuria, bins=40, alpha=0.7, color='red', label='Muestras Condición Poliuria')
plt.title('Distribución del Volumen de Orina Diario en la Población Simulada')
plt.xlabel('Volumen de Orina (ml/día)')
plt.ylabel('Frecuencia (N° de individuos)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# --- Etapa 4: Visualizar las Curvas de Verosimilitud Teóricas ---

plt.figure(figsize=(12, 7))
x = np.linspace(0, 7000, 1000)
pdf_normal = norm.pdf(x, loc=media_normal, scale=escala_normal)
pdf_poliuria = norm.pdf(x, loc=media_poliuria, scale=escala_poliuria)
plt.plot(x, pdf_normal, color='blue', label='Verosimilitud Condición Normal')
plt.plot(x, pdf_poliuria, color='red', label='Verosimilitud Poliuria')
y_min = np.minimum(pdf_normal, pdf_poliuria)
plt.fill_between(x, y_min, color='purple', alpha=0.5, label='Traslape (Ambigüedad)')
plt.axvline(umbral, color='green', linestyle='--', linewidth=2, label=f'Umbral = {umbral} ml')
plt.title('Funciones de Verosimilitud (PDF) con Umbral de Clasificación')
plt.xlabel('Volumen de Orina (ml/día)')
plt.ylabel('Densidad de Probabilidad')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# --- Etapa 5: Clasificador por Umbral y Evaluación ---
print("\n" + "="*50)
print("\n--- 1. Evaluación del CLASIFICADOR POR UMBRAL ---")

df['prediccion_umbral'] = np.where(df['volumen_orina_ml'] > umbral, 'Poliuria', 'Normal')
target_names = ['Normal', 'Poliuria']

# --- Cálculo de métricas binarias ---
matriz_umbral = confusion_matrix(df['condicion_real'], df['prediccion_umbral'], labels=target_names)
tn, fp, fn, tp = matriz_umbral.ravel()

accuracy_u = (tp + tn) / (tp + tn + fp + fn)
precision_u = tp / (tp + fp) if (tp + fp) > 0 else 0
recall_u = tp / (tp + fn) if (tp + fn) > 0 else 0 # Sensibilidad
especificidad_u = tn / (tn + fp) if (tn + fp) > 0 else 0
f1_u = 2 * (precision_u * recall_u) / (precision_u + recall_u) if (precision_u + recall_u) > 0 else 0


print("\nMétricas de Desempeño (Umbral):")
print(f"  - Accuracy:      {accuracy_u:.4f}")
print(f"  - Precisión:     {precision_u:.4f} (para 'Poliuria')")
print(f"  - Recall (Sens.):  {recall_u:.4f} (para 'Poliuria')")
print(f"  - F1-Score:      {f1_u:.4f} (para 'Poliuria')")
print(f"  - Especificidad: {especificidad_u:.4f} (para 'Normal')")


matriz_umbral_pct = matriz_umbral.astype('float') / matriz_umbral.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(8, 6))
sns.heatmap(matriz_umbral_pct, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Etiqueta Real')
plt.xlabel('Etiqueta Predicha')
plt.title('Matriz de Confusión Porcentual (Clasificador Umbral)')
plt.show()


# --- Etapa 6: Clasificador Bayesiano y Evaluación ---
print("\n" + "="*50)
print("\n--- 2. Evaluación del CLASIFICADOR BAYESIANO ---")

df['verosimilitud_normal'] = norm.pdf(df['volumen_orina_ml'], loc=media_normal, scale=escala_normal)
df['verosimilitud_poliuria'] = norm.pdf(df['volumen_orina_ml'], loc=media_poliuria, scale=escala_poliuria)
df['prior_poliuria'] = df['prob_poliuria']
df['prior_normal'] = 1 - df['prior_poliuria']
df['posterior_poliuria'] = df['verosimilitud_poliuria'] * df['prior_poliuria']
df['posterior_normal'] = df['verosimilitud_normal'] * df['prior_normal']
df['prediccion_bayesiana'] = np.where(df['posterior_poliuria'] > df['posterior_normal'], 'Poliuria', 'Normal')

# --- Cálculo de métricas binarias ---
matriz_bayesiana = confusion_matrix(df['condicion_real'], df['prediccion_bayesiana'], labels=target_names)
tn_b, fp_b, fn_b, tp_b = matriz_bayesiana.ravel()

accuracy_b = (tp_b + tn_b) / (tp_b + tn_b + fp_b + fn_b)
precision_b = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0
recall_b = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0 # Sensibilidad
especificidad_b = tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0
f1_b = 2 * (precision_b * recall_b) / (precision_b + recall_b) if (precision_b + recall_b) > 0 else 0

print("\nMétricas de Desempeño (Bayesiano):")
print(f"  - Accuracy:      {accuracy_b:.4f}")
print(f"  - Precisión:     {precision_b:.4f} (para 'Poliuria')")
print(f"  - Recall (Sens.):  {recall_b:.4f} (para 'Poliuria')")
print(f"  - F1-Score:      {f1_b:.4f} (para 'Poliuria')")
print(f"  - Especificidad: {especificidad_b:.4f} (para 'Normal')")


matriz_bayesiana_pct = matriz_bayesiana.astype('float') / matriz_bayesiana.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(matriz_bayesiana_pct, annot=True, fmt='.2%', cmap='viridis',
            xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Etiqueta Real')
plt.xlabel('Etiqueta Predicha')
plt.title('Matriz de Confusión Porcentual (Clasificador Bayesiano)')
plt.show()

print("\n--- Muestra del DataFrame con todos los cálculos ---")
columnas_relevantes = [
    'perfil', 'condicion_real', 'volumen_orina_ml',
    'prior_poliuria', 'posterior_poliuria', 'posterior_normal',
    'prediccion_umbral', 'prediccion_bayesiana'
]
print(df[columnas_relevantes].head())