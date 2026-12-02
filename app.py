"""
Panel web local del modelo BTC vs. Fed (LongX).

    .venv\\Scripts\\streamlit.exe run app.py --server.port 8501

Los datos y los modelos se calculan una vez por día (o al pulsar "Recargar datos").
Mover los controles de FedWatch solo recalcula la tasa esperada, los escenarios y la proyección.
"""
import io
from contextlib import redirect_stdout
from datetime import date
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st

import graficos_interactivos as gi
import modelo_btc_macro as mb

st.set_page_config(page_title="LongX · BTC vs. Fed", layout="wide")


# ------------------------------------------------------------------------------
# Datos y modelos (caché por día)
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Descargando datos y estimando los modelos (alrededor de 1 minuto)…")
def cargar(dia: str):
    hoy = pd.Timestamp(dia)
    buf = io.StringIO()
    with redirect_stdout(buf):
        d, m, fechas_ipc, flujos, ultimo_dia, historia = mb.construir_datos(hoy)
        ecm = mb.estimar_ecm(m)
        ecm_alt = mb.estimar_ecm(m, mb.CONTROLES_ECM_ALT)
        etf = mb.modelo_etf(flujos, ecm, ultimo_dia)
        mk = mb.modelo_markov(m)
        fechas_futuras = pd.date_range(start=m.index[-1], periods=mb.HORIZONTE_MESES + 1, freq="ME")
        gm = mb.modelo_garch(d, fechas_ipc)
        es = mb.estudio_eventos(d, ultimo_dia)
        cz = mb.estudio_cruces(historia, m, ultimo_dia)
        corr = mb.tabla_correlaciones(d, m)
        ciclos = mb.tabla_ciclos_fed(d, ultimo_dia)
        # Análogos: no dependen de FedWatch, así que se calculan una vez por día
        an = mb.estudio_analogos(historia, cz["ciclos"], ultimo_dia)
    return dict(hoy=hoy, d=d, m=m, fechas_ipc=fechas_ipc, ultimo_dia=ultimo_dia, ecm=ecm, ecm_alt=ecm_alt, etf=etf, mk=mk,
                historia=historia, an=an,
                fechas_futuras=fechas_futuras, gm=gm, es=es, cz=cz, corr=corr, ciclos=ciclos, log=buf.getvalue())


def fmt_pct(x, dec=1):
    return "n/d" if pd.isna(x) else f"{x:+.{dec}%}"


# ------------------------------------------------------------------------------
# Barra lateral: FedWatch
# ------------------------------------------------------------------------------
st.sidebar.header("CME FedWatch")
st.sidebar.caption("Probabilidades (%) para la próxima reunión FOMC. Deben sumar 100.")
valores = {}
for pb, defecto in mb.FEDWATCH_PCT.items():
    valores[pb] = st.sidebar.number_input(f"{pb:+d} pb", min_value=0.0, max_value=100.0,
                                          value=float(defecto), step=1.0, key=f"fw{pb}")
fecha_fw = st.sidebar.date_input("Fecha de las probabilidades", value=pd.Timestamp(mb.FEDWATCH_FECHA).date())
prob27 = st.sidebar.slider("Prob. acumulada de alzas en 2027 (%)", 0, 100,
                           int(round(mb.PROB_ALZAS_ADICIONALES_2027 * 100)))
total = sum(valores.values())
st.sidebar.metric("Suma", f"{total:.1f} %")
if st.sidebar.button("Recargar datos"):
    cargar.clear()

st.title("LongX · Modelo BTC vs. Fed, curva del Tesoro y liquidez")

if abs(total - 100) > 0.5:
    st.error(f"Las probabilidades FedWatch suman {total:.1f} %; ajústalas para que sumen 100 %.")
    st.stop()

dia_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
R = cargar(f"{dia_utc:%Y-%m-%d}")
d, m, ecm, etf, mk, gm, es, cz = R["d"], R["m"], R["ecm"], R["etf"], R["mk"], R["gm"], R["es"], R["cz"]

args = SimpleNamespace(fedwatch=",".join(f"{pb}:{v}" for pb, v in valores.items()),
                       fecha_fedwatch=f"{fecha_fw:%Y-%m-%d}", prob_alzas_2027=None)
probs, e_dr, _, proxima, avisos = mb.preparar_fedwatch(args, R["hoy"])
for a in avisos:
    st.warning(a.capitalize())

escenarios = mb.preparar_escenarios(e_dr, prob27 / 100)
proy, estados = mb.proyectar(m, d, ecm, etf, escenarios, R["fechas_futuras"])
sigma_acum, vol_mes1 = mb.bandas_garch(gm, R["fechas_futuras"], estados["Base (FedWatch)"])
proy_alt, _ = mb.proyectar(m, d, R["ecm_alt"], etf, escenarios, R["fechas_futuras"])
comp = mb.comparar_ecm(ecm, R["ecm_alt"], proy, proy_alt)
fz = mb.estimar_fondo(R["historia"], cz["ciclos"], R["ultimo_dia"], proy, sigma_acum)
ancla = m["BTC"].iloc[-1]

# ------------------------------------------------------------------------------
# Indicadores
# ------------------------------------------------------------------------------
st.caption(f"Datos hasta el {R['ultimo_dia']:%d-%m-%Y} (último día completo). Modelos mensuales hasta "
           f"{m.index[-1]:%m-%Y}. Próxima reunión FOMC: {proxima:%d-%m-%Y}." if proxima is not None else "")
c = st.columns(7)
c[0].metric("BTC (último cierre)", f"${d['BTC'].iloc[-1]:,.0f}")
c[1].metric("Bono 5Y", f"{d['DGS5'].iloc[-1]:.2f} %")
c[2].metric("Bono 10Y", f"{d['DGS10'].iloc[-1]:.2f} %")
c[3].metric("Fed (techo)", f"{d['DFEDTARU'].iloc[-1]:.2f} %")
c[4].metric("MOVE", f"{d['MOVE'].iloc[-1]:.1f}")
c[5].metric("E[Δr] FedWatch", f"{e_dr * 100:+.1f} pb")
act = cz["actual"]
c[6].metric("Cruce SMA50/200", "De la muerte" if act["estado"] == "Muerte" else "Dorado",
            f"SMA50 {act['distancia']:+.1%} vs. SMA200", delta_color="off")

st.subheader(f"Proyección a 12 meses (ancla: cierre de {m.index[-1]:%m-%Y}, ${ancla:,.0f})")
c = st.columns(3)
s12 = sigma_acum.iloc[-1]
for col, (nombre, serie) in zip(c, proy.items()):
    fin = serie.iloc[-1]
    col.metric(nombre, f"${fin:,.0f}", f"{fin / ancla - 1:+.1%}")
    col.caption(f"Banda ±1σ: \\${fin * np.exp(-s12):,.0f} – \\${fin * np.exp(s12):,.0f}  \n"
                f"Técnico: {mb.describir_estado(estados[nombre])}")
    alt = proy_alt[nombre].iloc[-1]
    col.caption(f"Sin la variable de ciclo: \\${alt:,.0f} ({alt / ancla - 1:+.1%})")

fig = mb.graficar(d, m, proy, sigma_acum, mk, etf, e_dr, R["ultimo_dia"], mostrar=False, guardar=False, estados=estados,
                  historia=R["historia"], ciclos=cz["ciclos"], fondo=fz)
finales = {k: v.iloc[-1] for k, v in proy.items()}
st.pyplot(fig, clear_figure=True,
          alt=f"BTC proyectado a 12 meses: {', '.join(f'{k} {v:,.0f} dólares' for k, v in finales.items())}; "
              "con la señal técnica, el ciclo de 4 años y la zona de fondo, la correlación con el 10Y, el régimen de Markov "
              "y los flujos de ETF")

# ------------------------------------------------------------------------------
# Detalle por módulo
# ------------------------------------------------------------------------------
tabs = st.tabs(["Correlación y ciclos", "ARDL-ECM", "ETF", "Markov-Switching", "GARCH", "FOMC y FedWatch",
                "Cruce de la muerte", "Ciclo y fondo", "Análogos", "Salida completa"])

with tabs[0]:
    st.markdown("**Correlación de BTC con cada variable, por horizonte (2020–hoy)**")
    st.dataframe(R["corr"].map(fmt_pct), alt="Correlación de BTC con cada variable macro en tres horizontes")
    st.markdown("**Ciclos de la Fed desde 2020** (techo de la tasa objetivo)")
    ciclos = R["ciclos"].copy()
    ciclos["Retorno BTC"] = ciclos["Retorno BTC"].map(fmt_pct)
    ciclos["Δ M2"] = ciclos["Δ M2"].map(fmt_pct)
    st.dataframe(ciclos, hide_index=True, alt="Retorno de BTC en cada ciclo de la Fed desde 2020")

with tabs[1]:
    a = ecm["alpha"]
    vida = np.log(0.5) / np.log(1 + a) if -1 < a < 0 else np.nan
    bt = ecm["bounds"]
    c = st.columns(4)
    c[0].metric("Velocidad de ajuste α", f"{a:.3f}", f"p = {ecm['uecm'].pvalues['ln_btc.L1']:.3f}", delta_color="off")
    c[1].metric("Vida media de un desvío", f"{vida:.1f} meses" if pd.notna(vida) else "n/d")
    if bt is not None:
        sup = bt.critical_values.loc[95.0, "upper"]
        c[2].metric("Bounds test F", f"{ecm['bounds_F']:.2f}", f"cota sup. 5 %: {sup:.2f}", delta_color="off")
    c[3].metric("Brecha vs. equilibrio", f"{np.exp(ecm['brecha'].iloc[-1]) - 1:+.1%}")
    medias = m[mb.VARS_LARGO_PLAZO].mean()
    filas = []
    for v, r in ecm["lp"].iterrows():
        efecto = (f"+1 % → BTC {r['beta']:+.2f} %" if v.startswith("ln_")
                  else f"+25 pb → BTC {np.exp(0.25 * r['beta']) - 1:+.1%}")
        filas.append({"Variable": mb.NOMBRES[v], "β largo plazo": round(r["beta"], 3), "Error est.": round(r["se"], 3),
                      "p-valor": round(r["p"], 3), "Efecto": efecto})
    st.markdown("**Relación de largo plazo (ln BTC)**")
    st.dataframe(pd.DataFrame(filas), hide_index=True, alt="Elasticidades de largo plazo del ECM por variable")
    st.markdown("**Equilibrio macro vs. precio real**")
    st.line_chart(pd.DataFrame({"BTC real": m["BTC"], "Equilibrio ECM": np.exp(ecm["equilibrio"])}),
                  alt=f"Precio de BTC frente a su equilibrio macro; brecha actual {np.exp(ecm['brecha'].iloc[-1]) - 1:+.0%}")

with tabs[2]:
    if etf is None:
        st.info("Sin datos de flujos de ETF.")
    else:
        o = etf["ols"]
        st.markdown("Residuo del ECM = a + b·flujo(t) + c·flujo(t−1), con flujos en USD miles de millones por mes, desde 2024.")
        st.dataframe(pd.DataFrame({
            "Coeficiente": [o.params["flujo_bn"], o.params["flujo_bn_L1"]],
            "p-valor": [o.pvalues["flujo_bn"], o.pvalues["flujo_bn_L1"]],
        }, index=["b · mismo mes", "c · mes anterior"]).round(4), alt="Efecto de los flujos de ETF sobre el residuo del ECM")
        st.write(("✅ El efecto rezagado entra en la proyección." if etf["usar"] else
                  "El efecto rezagado (el único que sirve para proyectar) no es significativo, así que no entra en la proyección. "
                  "El efecto del mismo mes refleja en parte flujos que siguen al precio."))
        st.bar_chart(etf["mensual"].rename("Flujo neto (USD miles de millones)"),
                     alt=f"Flujos netos mensuales de los ETF de BTC al contado; último mes {etf['mensual'].iloc[-1]:+.1f} mil millones")

with tabs[3]:
    res = mk["res"]
    filas = []
    for i, nombre in [(mk["i_neg"], "Tasa libre de riesgo"), (mk["i_pos"], "Cobertura fiscal")]:
        k = mb._param_beta(res, i)
        filas.append({"Régimen": nombre, "β 10Y": round(res.params[k], 3), "p-valor": round(res.pvalues[k], 3),
                      "+25 pb en 10Y → BTC en el mes": fmt_pct(np.exp(0.25 * res.params[k]) - 1),
                      "Duración esperada (meses)": round(mk["duraciones"][i], 1)})
    st.dataframe(pd.DataFrame(filas), hide_index=True, alt="Sensibilidad de BTC al bono 10Y en cada régimen de Markov")
    st.metric("Probabilidad actual de 'Cobertura fiscal'", f"{mk['prob_pos'].iloc[-1]:.1%}")
    st.line_chart(mk["prob_pos"].rename("Prob. régimen 'Cobertura fiscal'"),
                  alt=f"Probabilidad del régimen de cobertura fiscal en el tiempo; hoy {mk['prob_pos'].iloc[-1]:.0%}")

with tabs[4]:
    res = gm["res"]
    c = st.columns(3)
    c[0].metric("Vol. próximo mes (1σ)", f"±{vol_mes1:.1%}")
    c[1].metric("Varianza día FOMC", f"{gm['mult']['fomc']:.2f}×")
    c[2].metric("Varianza día IPC", f"{gm['mult']['ipc']:.2f}×")
    st.dataframe(pd.DataFrame({"Coeficiente": res.params, "p-valor": res.pvalues}).round(4),
                 alt="Coeficientes del modelo GARCH diario con sus p-valores")

with tabs[5]:
    s, an = es["sorpresa"], es["anticipacion"]
    c = st.columns(2)
    c[0].metric("Sorpresa: +1 pp en el 2Y el día", fmt_pct(np.exp(s.params["sorpresa"]) - 1),
                f"p = {s.pvalues['sorpresa']:.3f}", delta_color="off")
    c[1].metric(f"Anticipación: +1 pp en el 2Y ({es['ventana']} días previos)", fmt_pct(np.exp(an.params["anticipacion"]) - 1),
                f"p = {an.pvalues['anticipacion']:.3f}", delta_color="off")
    st.markdown(f"**Reacción estimada de BTC el día de la decisión** (E[Δr] = {e_dr * 100:+.1f} pb ya descontado)")
    st.dataframe(pd.DataFrame([{
        "Resultado": f"{dr * 100:+.0f} pb", "Probabilidad": f"{p:.1%}", "Sorpresa (pb)": round((dr - e_dr) * 100, 1),
        "BTC ese día": fmt_pct(np.exp(s.params["sorpresa"] * (dr - e_dr)) - 1, 2),
    } for dr, p in probs.items()]), hide_index=True, alt="Reacción estimada de BTC según el resultado de la próxima reunión FOMC")
    st.caption("El bono a 2 años reacciona menos que 1 a 1 a la tasa de la Fed; tomar la escala como aproximación.")

with tabs[6]:
    act = cz["actual"]
    c = st.columns(4)
    c[0].metric("Estado actual", "Cruce de la muerte" if act["estado"] == "Muerte" else "Cruce dorado",
                f"desde {act['desde']:%d-%m-%Y}" if act["desde"] is not None else None, delta_color="off")
    c[1].metric(f"SMA{mb.SMA_CORTA}", f"${act['sma_c']:,.0f}")
    c[2].metric(f"SMA{mb.SMA_LARGA}", f"${act['sma_l']:,.0f}")
    c[3].metric("Distancia SMA corta vs. larga", f"{act['distancia']:+.1%}")
    st.markdown("**Estado proyectado por escenario** (recalculado sobre la trayectoria de cada escenario)")
    st.dataframe(pd.DataFrame({"Escenario": list(estados), "Señal técnica": [mb.describir_estado(v) for v in estados.values()]}),
                 hide_index=True, alt="Señal técnica proyectada en cada escenario")
    st.markdown(f"**Ciclo de 4 años (halving a halving).** Hoy: {act['fase_ciclo']}, "
                f"mes {act['mes_ciclo']:.0f} desde el halving de abril de 2024.")
    st.dataframe(mb.vista_ciclos(cz["ciclos"]), hide_index=True, alt="Ciclos de 4 años de BTC: máximos, mínimos y duración de cada fase")
    st.caption("* Mínimo del ciclo en curso aún no confirmado. El máximo de diciembre de 2013 es anterior a los datos de Yahoo.")
    st.markdown("**¿Qué hizo BTC después de cada cruce?** (toda la historia disponible)")
    c = st.columns(2)
    for col, tipo in zip(c, ("Muerte", "Dorado")):
        r = mb.resumen_cruces(cz["tabla"], tipo).copy()
        for k in ("Media", "Mediana", "Peor", "Mejor"):
            r[k] = r[k].map(fmt_pct)
        r["% al alza"] = r["% al alza"].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
        r["Casos"] = r["Casos"].astype(int)
        nombre_cruce = "de la muerte" if tipo == "Muerte" else "dorado"
        col.markdown(f"Después de un cruce **{nombre_cruce}**")
        col.dataframe(r, alt=f"Retorno de BTC en cada horizonte después de un cruce {nombre_cruce}")
    t = cz["tabla"].copy()
    for col in ["Desde máx. 12m"] + [f"{h} días" for h in mb.HORIZONTES_CRUCE] + ["Caída máx. 180d", "Subida máx. 180d"]:
        t[col] = t[col].map(fmt_pct)
    solo = st.radio("Mostrar", ["Todos", "Solo cruces de la muerte", "Solo cruces dorados"], horizontal=True)
    if solo != "Todos":
        t = t[t["Tipo"] == ("Muerte" if "muerte" in solo else "Dorado")]
    st.dataframe(t, hide_index=True, alt="Todos los cruces SMA50/SMA200 de la historia y lo que hizo BTC después")
    b, pb = ecm["uecm"].params["cm_L1"], ecm["uecm"].pvalues["cm_L1"]
    st.markdown(f"- **ECM:** con cruce de la muerte vigente al cierre del mes anterior, BTC {fmt_pct(np.exp(b) - 1)} en el mes "
                f"(p = {pb:.3f}), controlando macro y equilibrio.\n"
                f"- **GARCH diario:** {gm['res'].params['cruce_muerte']:+.3f} % por día (p = {gm['res'].pvalues['cruce_muerte']:.3f}); "
                f"varianza {gm['mult']['muerte']:.2f}× en régimen de muerte vs. {gm['mult']['dorado']:.2f}× en dorado.")
    st.caption("Señal técnica construida con el propio precio: entra rezagada para no explicar el precio consigo mismo.")
    st.line_chart(d[["BTC", "SMA_C", "SMA_L"]].iloc[-730:].rename(
        columns={"SMA_C": f"SMA{mb.SMA_CORTA}", "SMA_L": f"SMA{mb.SMA_LARGA}"}),
        alt=f"BTC y sus medias de {mb.SMA_CORTA} y {mb.SMA_LARGA} días en los últimos dos años; "
            f"SMA{mb.SMA_CORTA} {act['distancia']:+.1%} frente a SMA{mb.SMA_LARGA}")

with tabs[7]:
    act = cz["actual"]
    c = st.columns(5)
    c[0].metric("ATH del ciclo", f"${fz['ath']:,.0f}", f"{fz['f_ath']:%d-%m-%Y}", delta_color="off")
    c[1].metric("Hoy vs. ATH", f"{fz['hoy'] / fz['ath'] - 1:+.0%}", f"{fz['meses_desde_ath']:.1f} meses desde el ATH",
                delta_color="off")
    c[2].metric("Mínimo del ciclo hasta ahora", f"${fz['minimo_actual']:,.0f}", f"{fz['f_minimo_actual']:%d-%m-%Y}",
                delta_color="off")
    c[3].metric(f"SMA {mb.SMA_SEMANAS} semanas", f"${fz['sma_200s']:,.0f}")
    c[4].metric("Fase del ciclo", act["fase_ciclo"], f"mes {act['mes_ciclo']:.0f} desde el halving", delta_color="off")
    q1, med, q3 = fz["zona"]
    v0, v1 = fz["ventana"]
    st.markdown(f"**Zona central de fondo (cuartiles de los métodos históricos):** \\${q1:,.0f} – \\${q3:,.0f}, "
                f"mediana \\${med:,.0f}.  \n**Ventana por calendario** (meses del ATH al mínimo en ciclos anteriores): "
                f"{v0:%m-%Y} a {v1:%m-%Y}.")
    st.dataframe(mb.vista_fondo(fz), hide_index=True, alt="Niveles de referencia para el fondo del ciclo, por método")
    st.caption("Niveles de referencia por analogía con 2-3 ciclos, no predicciones. El mínimo del ciclo solo se confirma "
               "cuando BTC sube más de 50 % desde él.")
    if "bajista_cal" in ecm["controles"]:
        b, pb = ecm["uecm"].params["bajista_cal"], ecm["uecm"].pvalues["bajista_cal"]
        st.markdown(f"**En el ECM:** la ventana bajista del ciclo (meses {mb.FASE_BAJISTA_MESES[0]}-{mb.FASE_BAJISTA_MESES[1]} "
                    f"desde el halving) resta {fmt_pct(np.exp(b) - 1)} por mes (p = {pb:.3f}).")
    st.markdown("**Sensibilidad del ECM a la variable de ciclo**")
    v = comp.set_index("Especificación").T
    st.dataframe(v.map(lambda x: f"{x:.3f}" if isinstance(x, float) else x),
                 alt="ECM con y sin la variable de ciclo: ajuste, elasticidades y proyección")
    st.caption("La ventana bajista vale 0 en los 12 meses proyectados, así que el modelo con ciclo proyecta más alza. "
               "Columnas '12m' y 'Brecha' en fracción (0.29 = +29 %).")

with tabs[8]:
    ana = R["an"]
    st.markdown("**La historia no se repite, pero rima.** Momentos anteriores más parecidos a hoy, buscados de tres "
                "formas, y lo que hizo BTC después. Solo cuentan ciclos anteriores (antes del ATH de este ciclo), "
                "con un análogo por episodio.")
    c = st.columns(4)
    for col, (_, r) in zip(c, ana["resumen"].iterrows()):
        col.metric(f"{r['Método']}: mediana a 365 días", f"{r['Mediana 365 días']:+.0%}",
                   f"caída máx. en 180 días (mediana) {r['Mediana caída máx. 180d']:+.0%}", delta_color="off")
    tema = st.context.theme.type
    paneles = [
        ("1 · Por estado del mercado (ciclo, técnico y macro)", "an_estado", gi.abanico(ana, "estado")),
        (f"2 · Por forma de los últimos {ana['ventana']} días", "an_forma", gi.abanico(ana, "forma")),
        ("3 · Reloj del ATH: misma distancia desde el máximo", "an_ath", gi.reloj(ana, "ATH", tema)),
        ("4 · Reloj del halving: misma distancia desde el halving", "an_halving", gi.reloj(ana, "Halving", tema)),
    ]
    for fila in (paneles[:2], paneles[2:]):
        for col, (titulo, clave, (opcion, alt)) in zip(st.columns(2), fila):
            col.markdown(f"**{titulo}**")
            col.echarts_chart(opcion, height=gi.ALTO, key=clave, alt=alt)
    st.caption("Pasa el cursor sobre un gráfico para leer cada línea en ese día; clic en la leyenda para ocultar o "
               "mostrar una serie; rueda del mouse o barra inferior para acercar un tramo. Arriba, cada análogo está "
               "reescalado para que su día 0 coincida con el precio de hoy. Abajo, los triángulos marcan el mínimo "
               "de cada ciclo; el del ciclo en curso aún no está confirmado.")
    st.markdown(f"**1 · Por estado del mercado** ({len(mb.VARS_ANALOGOS)} variables de ciclo, técnico, momentum, "
                f"volatilidad y macro, estandarizadas). Distancia: 0 = idéntico; la mediana de todos los días es "
                f"{ana['dist_tipica']:.2f}.")
    st.dataframe(mb.vista_comparacion(ana), alt="Variables de estado de hoy frente a cada análogo")
    st.dataframe(mb.vista_analogos(ana["estado"]), hide_index=True,
                 alt="Análogos por estado del mercado y lo que hizo BTC después")
    st.markdown(f"**2 · Por forma de los últimos {ana['ventana']} días** (log-precio alineado en el último día; solo "
                f"tramos con correlación ≥ {mb.ANALOGOS_CORR_MIN}). Ajuste: cuánto menor es el error que el de un "
                "camino plano.")
    st.dataframe(mb.vista_analogos(ana["trayectoria"]), hide_index=True,
                 alt="Análogos por forma de la trayectoria reciente y lo que hizo BTC después")
    st.markdown("**3 · Mismo punto del reloj del ciclo** (misma distancia desde el ATH y desde el halving)")
    st.dataframe(mb.vista_analogos(ana["relojes"]), hide_index=True,
                 alt="Dónde estaban los ciclos anteriores a la misma distancia del ATH y del halving, y qué pasó después")
    st.caption("Son pocos episodios (3 ciclos completos) y se solapan entre métodos: sirven para encuadrar escenarios, "
               "no como probabilidades.")

with tabs[9]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        mb.imprimir_ecm(ecm, m)
        mb.imprimir_etf(etf)
        mb.imprimir_markov(mk)
        mb.imprimir_garch(gm, vol_mes1)
        mb.imprimir_eventos(es, probs, e_dr, proxima)
        mb.imprimir_cruces(cz, ecm, gm, R["ultimo_dia"])
        mb.imprimir_ciclos(cz)
        mb.imprimir_comparacion_ecm(comp)
        mb.imprimir_fondo(fz)
        mb.imprimir_analogos(R["an"])
    st.code(buf.getvalue(), language=None)
