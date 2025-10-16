import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, f1_score
import seaborn as sns

# --- Etapa 1: Definir Parámetros para POLAQUIURIA ---

# Proporción de cada perfil en la población total (sin cambios)
proporciones_perfil = {
    'Normal (Sin Factores)': 0.81,
    'Adulto Mayor (Solo)': 0.10,
    'Diabetes T2 (Solo)': 0.04,
    'AM y Diabetes T2': 0.05
}

# Prevalencia (prior) de tener Polaquiuria (asumimos la misma lógica de riesgo)
prevalencia_polaquiuria = {
    'Normal (Sin Factores)': 0.020,  # 2.0%
    'Adulto Mayor (Solo)': 0.058,  # 5.8%
    'Diabetes T2 (Solo)': 0.093,  # 9.3%
    'AM y Diabetes T2': 0.234   # 23.4%
}

# Parámetros de Distribución y Umbral para NÚMERO DE MICCIONES
media_normal = 4
escala_normal = 1
media_polaquiuria = 7
escala_polaquiuria = 1
umbral = 5.5  # Punto medio entre 4 y 7

# Parámetros de la simulación
n = 1000
np.random.seed(42) # Para reproducibilidad

# --- Etapa 2: Generar la Población y Asignar Condiciones ---

perfiles = list(proporciones_perfil.keys())
proporciones = list(proporciones_perfil.values())
poblacion_perfiles = np.random.choice(perfiles, size=n, p=proporciones)
df = pd.DataFrame({'perfil': poblacion_perfiles})
df['prob_polaquiuria'] = df['perfil'].map(prevalencia_polaquiuria)
df['condicion_real'] = np.where(np.random.rand(n) < df['prob_polaquiuria'], 'Polaquiuria', 'Normal')

# Generar el número de micciones
micciones_generadas = np.where(
    df['condicion_real'] == 'Polaquiuria',
    np.random.normal(loc=media_polaquiuria, scale=escala_polaquiuria, size=n),
    np.random.normal(loc=media_normal, scale=escala_normal, size=n)
)
# Asegurar que los valores sean enteros no negativos
df['micciones_diarias'] = np.round(np.maximum(0, micciones_generadas)).astype(int)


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
micciones_normal = df[df['condicion_real'] == 'Normal']['micciones_diarias']
micciones_polaquiuria = df[df['condicion_real'] == 'Polaquiuria']['micciones_diarias']
# Usar bins discretos para el histograma de conteo
max_val = df['micciones_diarias'].max()
plt.hist(micciones_normal, bins=np.arange(0, max_val + 2)-0.5, alpha=0.7, color='blue', label='Muestras Condición Normal')
plt.hist(micciones_polaquiuria, bins=np.arange(0, max_val + 2)-0.5, alpha=0.7, color='red', label='Muestras Condición Polaquiuria')
plt.title('Distribución del Número de Micciones Diarias en la Población Simulada')
plt.xlabel('Número de Micciones Diarias')
plt.ylabel('Frecuencia (N° de individuos)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(np.arange(0, max_val + 1, 1)) # Ticks enteros en el eje x
plt.show()

# --- Etapa 4: Visualizar las Curvas de Verosimilitud Teóricas ---

plt.figure(figsize=(12, 7))
x = np.linspace(0, 12, 1000)
pdf_normal = norm.pdf(x, loc=media_normal, scale=escala_normal)
pdf_polaquiuria = norm.pdf(x, loc=media_polaquiuria, scale=escala_polaquiuria)
plt.plot(x, pdf_normal, color='blue', label='Verosimilitud Condición Normal')
plt.plot(x, pdf_polaquiuria, color='red', label='Verosimilitud Polaquiuria')
y_min = np.minimum(pdf_normal, pdf_polaquiuria)
plt.fill_between(x, y_min, color='purple', alpha=0.5, label='Traslape (Ambigüedad)')
plt.axvline(umbral, color='green', linestyle='--', linewidth=2, label=f'Umbral = {umbral}')
plt.title('Funciones de Verosimilitud (PDF) con Umbral de Clasificación')
plt.xlabel('Número de Micciones Diarias')
plt.ylabel('Densidad de Probabilidad')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# --- Etapa 5: Clasificador por Umbral y Evaluación ---
print("\n" + "="*50)
print("\n--- 1. Evaluación del CLASIFICADOR POR UMBRAL ---")

df['prediccion_umbral'] = np.where(df['micciones_diarias'] > umbral, 'Polaquiuria', 'Normal')
target_names = ['Normal', 'Polaquiuria']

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
print(f"  - Precisión:     {precision_u:.4f} (para 'Polaquiuria')")
print(f"  - Recall (Sens.):  {recall_u:.4f} (para 'Polaquiuria')")
print(f"  - F1-Score:      {f1_u:.4f} (para 'Polaquiuria')")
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

df['verosimilitud_normal'] = norm.pdf(df['micciones_diarias'], loc=media_normal, scale=escala_normal)
df['verosimilitud_polaquiuria'] = norm.pdf(df['micciones_diarias'], loc=media_polaquiuria, scale=escala_polaquiuria)
df['prior_polaquiuria'] = df['prob_polaquiuria']
df['prior_normal'] = 1 - df['prior_polaquiuria']
df['posterior_polaquiuria'] = df['verosimilitud_polaquiuria'] * df['prior_polaquiuria']
df['posterior_normal'] = df['verosimilitud_normal'] * df['prior_normal']
df['prediccion_bayesiana'] = np.where(df['posterior_polaquiuria'] > df['posterior_normal'], 'Polaquiuria', 'Normal')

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
print(f"  - Precisión:     {precision_b:.4f} (para 'Polaquiuria')")
print(f"  - Recall (Sens.):  {recall_b:.4f} (para 'Polaquiuria')")
print(f"  - F1-Score:      {f1_b:.4f} (para 'Polaquiuria')")
print(f"  - Especificidad: {especificidad_b:.4f} (para 'Normal')")


matriz_bayesiana_pct = matriz_bayesiana.astype('float') / matriz_bayesiana.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(matriz_bayesiana_pct, annot=True, fmt='.2%', cmap='viridis',
            xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Etiqueta Real')
plt.xlabel('Etiqueta Predicha')
plt.title('Matriz de Confusión Porcentual (Clasificador Bayesiano)')
plt.show()