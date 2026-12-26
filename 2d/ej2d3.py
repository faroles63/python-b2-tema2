"""
Enunciado:
Desarrolla un conjunto de funciones para realizar y visualizar un análisis de regresión lineal entre el número promedio
de habitaciones por vivienda (RM) y el valor medio de las viviendas ocupadas por sus propietarios (MEDV) en el conjunto
de datos de viviendas, utilizando `scipy.stats.linregress` y `matplotlib` para la visualización. El archivo CSV
'housing.csv' contiene datos relevantes para este análisis.

Las funciones a desarrollar son:
1. Realizar análisis de regresión lineal: `perform_linear_regression(data: pd.Dataframe, variable_1: str, variable_2: str)
que lee un archivo CSV y realiza una regresión lineal entre dos variables dadas, devolviendo la pendiente, la
intersección, el valor r, el valor p y el error estándar de la pendiente.
2. Graficar la regresión lineal y los puntos de datos: `plot_regression_line(data: pd.Dataframe, variable_1: str,
variable_2: str, slope: float, intercept: float)` que utiliza `matplotlib` para visualizar la línea de regresión lineal
junto con los puntos de datos de las dos variables seleccionadas.

Parámetros:
    data ( pd.Dataframe): Pandas dataframe que contiene los datos de vivienda.
    variable_1 (str): Nombre de la primera variable para el análisis de regresión (e.g., 'RM').
    variable_2 (str): Nombre de la segunda variable para el análisis de regresión (e.g., 'MEDV').
    slope (float): Pendiente de la línea de regresión lineal.
    intercept (float): Intersección de la línea de regresión lineal con el eje y.

Ejemplo de uso:
    slope, intercept, r_value, p_value, std_err = perform_linear_regression(data, 'RM', 'MEDV')
    plot_regression_line(data, 'RM', 'MEDV', slope, intercept)

Salida esperada:
    Una gráfica que muestra tanto los puntos de datos de RM vs MEDV como la línea de regresión lineal calculada.
"""

from pathlib import Path
import pandas as pd
from scipy.stats import linregress
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt


def perform_linear_regression(
    data: pd.DataFrame, variable_1: str, variable_2: str
) -> Tuple[float, float, float, float, float]:
    d = data[[variable_1, variable_2]].dropna()
    res = linregress(d[variable_1], d[variable_2])
    return (
        float(res.slope),
        float(res.intercept),
        float(res.rvalue),
        float(res.pvalue),
        float(res.stderr),
    )


def plot_regression_line(
    data: pd.DataFrame,
    variable_1: str,
    variable_2: str,
    slope: float,
    intercept: float,
    return_fig_ax_test=False,
):
    d = data[[variable_1, variable_2]].dropna()
    x = d[variable_1].to_numpy()
    y = d[variable_2].to_numpy()
    x_line = np.array([x.min(), x.max()])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, alpha=0.6, label="Dades")
    ax.plot(
        x_line, slope * x_line + intercept, color="red",
        label=f"y = {slope:.2f}x + {intercept:.2f}",
    )
    ax.set_xlabel(variable_1)
    ax.set_ylabel(variable_2)
    ax.set_title(f"Regressió lineal: {variable_2} en funció de {variable_1}")
    ax.legend()
    fig.tight_layout()

    if not return_fig_ax_test:
        plt.show()
    return fig, ax


# Para probar el código, descomenta este código
if __name__ == "__main__":
    current_dir = Path(__file__).parent
    HOUSING_CSV_PATH = current_dir / "data/housing.csv"
    variable_1 = "RM"
    variable_2 = "MEDV"
    data = pd.read_csv(HOUSING_CSV_PATH, skiprows=14)

    slope, intercept, r_value, p_value, std_err = perform_linear_regression(
        data, variable_1, variable_2
    )

    print(f"Anàlisi de regressió lineal entre {variable_1} i {variable_2}:")
    print(
        f"Pendent: {slope}, Intersecció: {intercept}, Valor r: {r_value}, "
        f"Valor p: {p_value}, Error estàndard: {std_err}"
    )

    fig, ax = plot_regression_line(
        data, variable_1, variable_2, slope, intercept, return_fig_ax_test=False
    )

