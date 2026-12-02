"""
Gráficos interactivos (Apache ECharts) del panel de Streamlit (app.py).

Cada función devuelve (opción, alt): la opción de ECharts como dict, con los datos en un DataFrame dentro de
`dataset.source` (Streamlit lo envía como Arrow y el botón "Show data" lo muestra como tabla), y una descripción
corta para lectores de pantalla.

Colores: las series sin color propio toman la paleta del tema, en orden (.streamlit/config.toml). La primera
posición de esa paleta es el color del texto, así que la primera serie de cada gráfico (BTC hoy o el ciclo en
curso) sale en tinta en modo claro y en modo oscuro; los análogos siguen el orden fijo de la paleta. Los ciclos
anteriores de los relojes llevan color propio (verde y violeta), distinto del de los análogos. Las etiquetas
de las marcas y del final de las líneas usan el color de texto del tema.
"""
import numpy as np
import pandas as pd

# Ciclos anteriores en los relojes, con el tono de cada modo (posiciones 7 y 8 de la paleta de config.toml)
COLORES_CICLO = {"light": {"2016": "#008a17", "2020": "#6a4ce2"},
                 "dark": {"2016": "#0aac23", "2020": "#9887ef"}}

ALTO = 440  # px de cada gráfico

_LINEA = {"type": "line", "showSymbol": False, "triggerLineEvent": True, "emphasis": {"focus": "series"}}
_ZOOM = [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}]
_REJILLA = {"top": 64, "bottom": 44, "right": 64}


def _eje_x(nombre, minimo, formato, maximo=None):
    eje = {"type": "value", "min": minimo, "name": nombre, "nameLocation": "middle", "nameGap": 28,
           "axisPointer": {"label": {"formatter": formato}}}
    if maximo is not None:
        eje["max"] = maximo
    return eje


def abanico(an, metodo):
    """Trayectorias de los análogos (por estado del mercado o por forma reciente), reescaladas para que su día 0
    coincida con el precio de hoy, junto a BTC en la ventana reciente."""
    cam = an["caminos_estado"] if metodo == "estado" else an["caminos"]
    hoy_p, piso = float(an["hoy_p"]), float(an["minimo_actual"])
    nombre_hoy = f"BTC, últimos {an['ventana']} días"
    df = pd.concat([an["camino_hoy"].rename(nombre_hoy), cam], axis=1).round(0).rename_axis("Día").reset_index()
    dia_fin = int(df["Día"].max())

    hoy = {**_LINEA, "name": nombre_hoy, "encode": {"x": "Día", "y": nombre_hoy}, "lineStyle": {"width": 3}, "z": 3,
           "markLine": {"symbol": "none", "silent": True, "data": [
               {"xAxis": 0, "label": {"formatter": f"Hoy · ${hoy_p:,.0f}", "position": "end"}},
               {"yAxis": round(piso), "label": {"formatter": f"Mínimo del ciclo ${piso:,.0f}",
                                                 "position": "insideStartTop"}},
           ]}}
    # Resumen en un solo punto: la mediana de los análogos al final (una mediana punto a punto salta entre líneas)
    finales = cam.iloc[-1].dropna() if len(cam.columns) else pd.Series(dtype=float)
    med = float(np.exp(np.log(finales).median())) if len(finales) else None
    if med is not None:
        hoy["markPoint"] = {"symbol": "circle", "symbolSize": 10, "data": [{
            "name": f"Mediana de los análogos a {dia_fin} días", "coord": [dia_fin, round(med)],
            "label": {"formatter": f"Mediana a {dia_fin} días\n${med:,.0f} ({med / hoy_p - 1:+.0%})",
                      "position": "top"}}]}
    series = [hoy] + [{**_LINEA, "name": c, "encode": {"x": "Día", "y": c}, "lineStyle": {"width": 1.5}}
                      for c in cam.columns]

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": _REJILLA,
        "xAxis": _eje_x("Días desde la fecha análoga (0 = hoy)", int(df["Día"].min()), "Día %d", dia_fin),
        # El eje sigue a los datos visibles: al acercar un tramo con el zoom, se reajusta
        "yAxis": {"type": "value", "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar", "showMinLabel": False, "showMaxLabel": False},
                  "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    que = "estado del mercado" if metodo == "estado" else f"forma de los últimos {an['ventana']} días"
    alt = f"Trayectorias de los {len(cam.columns)} análogos por {que}, reescaladas al precio de hoy"
    if med is not None:
        alt += f"; su mediana a {dia_fin} días es {med / hoy_p - 1:+.0%}"
    return opcion, alt


def reloj(an, cual, tema=None):
    """Reloj del ciclo: cada ciclo desde su ATH (caída desde el máximo) o desde su halving (múltiplo del precio de
    ese día), con el mínimo de cada ciclo y el punto de hoy. `tema` ("light"/"dark") elige el tono de los ciclos."""
    ath = cual == "ATH"
    escala = 1 if ath else 30.44
    eje = "Días desde el ATH" if ath else "Meses desde el halving"
    curvas, marcas, dias = an["curvas"][cual], an["marcas"][cual], an["dias"][cual]
    claves = sorted(curvas, key=lambda k: ("actual" not in k, k))  # el ciclo en curso primero: va en tinta
    nombre = {k: f"Ciclo {k[:4]}" + (" (en curso)" if "actual" in k else "") for k in claves}
    df = pd.DataFrame({nombre[k]: np.exp(curvas[k]) - (1 if ath else 0) for k in claves}).round(4)
    df.insert(0, eje, df.index if ath else (df.index / escala).round(2))
    colores = COLORES_CICLO["dark" if tema == "dark" else "light"]
    formato = "percent" if ath else "×%.2f"
    x_hoy = dias / escala

    series = []
    for k in claves:
        actual = "actual" in k
        xm, ym, confirmado = marcas[k]
        y_min = ym - 1 if ath else ym
        valor = f"{y_min:+.0%}" if ath else f"×{y_min:.2f}"
        s = {**_LINEA, "name": nombre[k], "encode": {"x": eje, "y": nombre[k]},
             "lineStyle": {"width": 3 if actual else 1.5}, "z": 3 if actual else 2,
             "endLabel": {"show": True, "formatter": k[:4] + (" (en curso)" if actual else "")},
             # Mínimo del ciclo: la etiqueta del ciclo en curso queda fija; las de los anteriores (que caen cerca
             # unas de otras) aparecen al pasar el cursor por el triángulo
             "markPoint": {"symbol": "triangle", "symbolSize": 12, "label": {"show": actual, "position": "bottom"},
                           "emphasis": {"label": {"show": True}}, "data": [{
                               "name": "Mínimo del ciclo", "coord": [round(xm / escala, 2), round(float(y_min), 4)],
                               "label": {"formatter": f"Mín. {valor}" + ("" if confirmado else " (sin confirmar)")}}]}}
        if actual:
            s["markLine"] = {"symbol": "none", "silent": True, "data": [{"xAxis": round(x_hoy, 2), "label": {
                "formatter": f"Hoy: día {dias}" if ath else f"Hoy: mes {x_hoy:.1f}", "position": "end"}}]}
        elif k[:4] in colores:
            s["itemStyle"] = {"color": colores[k[:4]]}
        series.append(s)

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": formato},
        "grid": _REJILLA,
        "xAxis": _eje_x("Días desde el máximo del ciclo (ATH)" if ath else "Meses desde el halving", 0,
                        "Día %d" if ath else "Mes %.1f"),
        "yAxis": ({"type": "value", "axisLabel": {"formatter": "percent"}} if ath else
                  {"type": "log", "logBase": 2, "axisLabel": {"formatter": "×{value}"}})
                 | {"axisPointer": {"label": {"formatter": formato}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    y_hoy = float(np.exp(curvas[claves[0]].iloc[-1]))
    rel = an["relojes"][an["relojes"]["Reloj"] == f"Días desde el {cual}"]
    pasados = int((rel["Meses desde el mínimo"] > 0).sum())
    hoy = (f"Caída desde el ATH en cada ciclo: hoy {y_hoy - 1:+.0%} a {dias} días del máximo" if ath else
           f"Precio como múltiplo del día del halving en cada ciclo: hoy ×{y_hoy:.2f} en el mes {x_hoy:.1f}")
    alt = f"{hoy}; en ese punto, el mínimo ya había pasado en {pasados} de {len(rel)} ciclos anteriores"
    return opcion, alt
