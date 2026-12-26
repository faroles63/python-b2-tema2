"""
Enunciado:
Explora el análisis de datos mediante la realización de una regresión lineal y la interpolación de un conjunto de datos.
Este ejercicio se centra en el uso de scipy.optimize para llevar a cabo una regresión lineal y en la aplicación de
scipy.interpolate para la interpolación de datos.

Implementa la función linear_regression_and_interpolation(data_x, data_y) que realice lo siguiente:
    - Regresión Lineal: Ajustar una regresión lineal a los datos proporcionados.
    - Interpolación: Crear una interpolación lineal de los mismos datos.

Adicionalmente, implementa la función plot_results(data_x, data_y, results) para graficar los datos originales,
la regresión lineal y la interpolación.

Parámetros:
    - data_x (List[float]): Lista de valores en el eje x.
    - data_y (List[float]): Lista de valores en el eje y correspondientes a data_x.
    - results (Dict): Resultados de la regresión lineal e interpolación.

Ejemplo:
    - Entrada:
        data_x = np.linspace(0, 10, 100)
        data_y = 3 - data_x + 2 + np.random.normal(0, 0.5, 100) # Datos con tendencia lineal y algo de ruido
    - Ejecución:
        results = linear_regression_and_interpolation(data_x, data_y)
        plot_results(data_x, data_y, results)
    - Salida:
        Un gráfico mostrando los datos originales, la regresión lineal y la interpolación.
"""

from scipy import interpolate
import numpy as np
import matplotlib.pyplot as plt
import typing as t


def linear_regression_and_interpolation(
    data_x: t.List[float], data_y: t.List[float]
) -> t.Dict[str, t.Any]:
    x = np.asarray(data_x, dtype=float)
    y = np.asarray(data_y, dtype=float)

    # Regressió lineal: polinomi de grau 1
    slope, intercept = np.polyfit(x, y, 1)
    fit_y = slope * x + intercept

    # Interpolació lineal
    interp_func = interpolate.interp1d(x, y, kind="linear")
    x_dense = np.linspace(x.min(), x.max(), 500)
    interp_y = interp_func(x_dense)

    return {
        "slope": slope,
        "intercept": intercept,
        "fit_y": fit_y,
        "interp_func": interp_func,
        "x_dense": x_dense,
        "interp_y": interp_y,
    }


def plot_results(data_x: t.List[float], data_y: t.List[float], results: t.Dict):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(data_x, data_y, color="gray", s=15, alpha=0.7, label="Dades originals")
    ax.plot(
        data_x, results["fit_y"], color="firebrick", linewidth=2,
        label=f"Regressió: y = {results['slope']:.2f}x + {results['intercept']:.2f}",
    )
    ax.plot(
        results["x_dense"], results["interp_y"], color="steelblue",
        linestyle="--", linewidth=1, label="Interpolació lineal",
    )

    ax.set_title("Regressió lineal i interpolació")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.legend(loc="best")
    plt.show()


# Si quieres probar tu código, descomenta las siguientes líneas y ejecuta el script
data_x = np.linspace(0, 10, 100)
data_y = 3 * data_x + 2 + np.random.normal(0, 2, 100)
results = linear_regression_and_interpolation(data_x, data_y)
plot_results(data_x, data_y, results)
