import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Parámetros (ajústalos si necesitas)
mu_normal, sigma_normal = 2000, 700
mu_poliuria, sigma_poliuria = 3500, 700

# Eje X y PDFs
x = np.linspace(0, 7000, 1000)
pdf_normal = norm.pdf(x, loc=mu_normal, scale=sigma_normal)
pdf_poliuria = norm.pdf(x, loc=mu_poliuria, scale=sigma_poliuria)

# Gráfico (sin línea de umbral)
plt.figure(figsize=(12, 7))
plt.plot(x, pdf_normal, label='Verosimilitud Condición Normal')
plt.plot(x, pdf_poliuria, label='Verosimilitud Poliuria')

# Sombreado del traslape (zona de ambigüedad)
y_min = np.minimum(pdf_normal, pdf_poliuria)
plt.fill_between(x, y_min, alpha=0.4, label='Traslape (Ambigüedad)')

plt.title('Distribuciones Probabilísticas de Volumen Urinario — Región de Ambigüedad Diagnóstica')
plt.xlabel('Volumen de Orina (ml/día)')
plt.ylabel('Densidad de Probabilidad')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Guardar y mostrar
out_path = 'gaussian_overlap_no_threshold.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()

print(f'Figura guardada en: {out_path}')
