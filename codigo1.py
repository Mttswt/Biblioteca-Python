import numpy as np
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt

# Crear datos simulados para regresión lineal
np.random.seed(42)
x = np.linspace(0, 10, 50)  # Variable independiente
# y = 2.5x + ruido normal (media=0, sigma=2)
y = 2.5 * x + np.random.normal(0, 2, 50)

# Crear DataFrame
df = pd.DataFrame({'x': x, 'y': y})

# Ajustar modelo de regresión lineal con Pingouin
reg = pg.linear_regression(df[['x']], df['y'])

print(reg)

# Predecir valores de y para línea de regresión
y_pred = reg['coef'][0] * x + reg['coef'][1]

# Graficar datos y línea de regresión
plt.scatter(x, y, label='Datos observados')
plt.plot(x, y_pred, color='red', label='Regresión lineal')
plt.xlabel('Variable independiente (x)')
plt.ylabel('Variable dependiente (y)')
plt.title('Regresión Lineal con Pingouin - Estimación y gráfica')
plt.legend()
plt.show()
