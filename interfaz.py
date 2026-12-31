"""IguanaSeg: comparar los modelos empatados del cuaderno 10 (clasificación de píxeles).

Ejecutar:  streamlit run interfaz.py

Muestra los puntajes FUERA DE PLIEGUE de las 129 fotos de desarrollo: cada foto la puntuó un modelo
entrenado sin su lugar (validación cruzada por lugar). Las 19 fotos de prueba no se usan aquí.
Cada modelo usa el suavizado (σ) y el porcentaje por foto que fijó el cuaderno 10: se marca como
iguana el p % de píxeles con mayor puntaje de cada foto.

La pestaña "Imágenes nuevas" usa los modelos de entrenar_modelos_app.py (entrenados con las 129 fotos
de desarrollo) sobre las fotos de imagenes_nuevas/ o una foto subida.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps
from PIL import Image

import funciones as F

st.set_page_config(page_title="IguanaSeg · modelos", layout="wide")
CARPETA_COMP = F.RUTA_RESULTADOS / "comparacion"


# ---------------------------------------------------------------------------
# Datos (en caché)
# ---------------------------------------------------------------------------
@st.cache_data
def leer_comparacion(marcas):
    """marcas: fechas de modificación de los archivos; si el cuaderno 10 se vuelve a ejecutar, cambian
    y la tabla se relee (sin esto la app seguiría usando la tabla vieja guardada en caché)."""
    comp = pd.read_csv(CARPETA_COMP / "tabla_comparacion.csv")
    sel = F.leer_json(F.RUTA_RESULTADOS / "seleccion.json")
    return comp, sel


@st.cache_data
def leer_tabla():
    t = F.cargar_tabla()
    return t[t["conjunto"] == "desarrollo"]


@st.cache_resource
def puntajes(modelo):
    """Archivo .npz abierto: cada foto se descomprime solo cuando se pide."""
    return np.load(F.RUTA_MODELOS / F.nombre_carpeta(modelo) / "puntajes_fuera_de_pliegue.npz")


@st.cache_data
def mapa_modelo(modelo, numero, sigma):
    """Puntaje fuera de pliegue de una foto, suavizado con el σ del modelo."""
    return F.suavizar_mapa(puntajes(modelo)[numero], referencia(numero)[1], sigma)


@st.cache_data
def referencia(numero):
    mv = np.load(F.RUTA_CARACT / f"{numero}_mascaras.npz")
    return mv["mascara"], mv["valido"]


@st.cache_data
def foto(numero, ruta):
    rgb, _ = F.preparar_imagen(Image.open(ruta))
    return rgb


def marcar(mapa, v, porcentaje):
    return F.marcar_porcentaje(mapa, v, porcentaje)[0]


def metricas(mapa, m, v, porcentaje):
    p, y = mapa[v], m[v].astype(bool)
    r = F.metricas_clasificacion(marcar(mapa, v, porcentaje)[v], y)
    return {"AUC-ROC": F.auc_roc(y.astype(int), p), "PR-AUC": F.pr_auc(y.astype(int), p),
            "F1": r["f1"], "Sensibilidad": r["sensibilidad"], "Precisión": r["precision"],
            "% marcado": 100 * (r["vp"] + r["fp"]) / len(y)}


@st.cache_data(show_spinner="Calculando métricas de las 129 fotos…")
def metricas_todas(modelo, porcentaje, sigma):
    filas = []
    for n, r in leer_tabla().iterrows():
        m, v = referencia(n)
        mp = mapa_modelo(modelo, n, sigma)
        filas.append({"foto": n, "lugar": r["lugar"], "pliegue": int(r["pliegue"]),
                      **metricas(mp, m, v, porcentaje),
                      "toca_iguana": bool((marcar(mp, v, porcentaje) & m.astype(bool)).any())})
    return pd.DataFrame(filas)


RUTA_APP = F.RUTA_RESULTADOS / "modelos_app"
CACHE_NUEVAS = F.RUTA_CARACT / "nuevas"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def hay_modelo_app(modelo):
    return (RUTA_APP / F.nombre_carpeta(modelo) / "modelo.joblib").exists()


@st.cache_resource(show_spinner="Cargando modelo…")
def modelo_app(modelo):
    import joblib
    return joblib.load(RUTA_APP / F.nombre_carpeta(modelo) / "modelo.joblib")


@st.cache_data(show_spinner="Prediciendo…")
def predecir_nueva(modelo, ruta_npz, sigma, _marca):
    z = np.load(ruta_npz)
    return z["rgb"], z["valido"], F.predecir_mapa(modelo_app(modelo), z["X"], z["valido"], sigma=sigma)



# ---------------------------------------------------------------------------
# Imágenes
# ---------------------------------------------------------------------------
def color_puntaje(mapa, v):
    """Mapa de puntaje en colores (magma), escalado entre percentiles 1 y 99 de la foto."""
    lo, hi = np.nanpercentile(mapa[v], [1, 99])
    x = np.clip((np.nan_to_num(mapa, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    img = (colormaps["magma"](x)[..., :3] * 255).astype(np.uint8)
    img[~v] = 0
    return img


def color_errores(rgb, m, pred):
    """Verde = iguana bien marcada; rojo = fondo marcado como iguana; azul = iguana no marcada."""
    out = (rgb * 0.45).astype(np.uint8)
    out[pred & m] = [40, 200, 70]
    out[pred & ~m] = [220, 50, 50]
    out[~pred & m] = [60, 120, 255]
    return out


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
comp, sel = leer_comparacion(tuple(p.stat().st_mtime for p in
                                   [CARPETA_COMP / "tabla_comparacion.csv", F.RUTA_RESULTADOS / "seleccion.json"]))
tabla = leer_tabla()
empatados = comp[comp["empatado"]].sort_values("auc_roc_media", ascending=False)
if "porcentaje" not in comp.columns or "porcentaje" not in sel:
    st.info("La tabla de comparación es de una versión anterior. Ejecuta el cuaderno 10 "
            "(10_comparacion_seleccion.ipynb) y recarga esta página.")
    st.stop()
porcentaje_de = dict(zip(comp["modelo"], comp["porcentaje"].astype(float)))
sigma_de = dict(zip(comp["modelo"], comp["sigma"].astype(int)))

st.title("IguanaSeg · clasificación de píxeles")
st.caption("Predicciones fuera de pliegue en las 129 fotos de desarrollo (validación cruzada por lugar): "
           "cada foto la puntuó un modelo que no vio su lugar al entrenar. Las fotos de prueba no se usan aquí. "
           "Cada píxel se clasifica como iguana o fondo; el puntaje se suaviza con sus vecinos (σ) y se marca "
           "el p % de píxeles con mayor puntaje de cada foto (p de mayor F1 en desarrollo).")

with st.sidebar:
    st.header("Opciones")
    etiqueta = {m: f"{m}  ★ elegido" if m == sel["modelo"] else m for m in empatados["modelo"]}
    modelo = st.selectbox("Modelo (empatados por la regla de 1 EE)", list(empatados["modelo"]),
                          index=list(empatados["modelo"]).index(sel["modelo"]), format_func=etiqueta.get)
    sigma = sigma_de[modelo]
    st.write(f"Suavizado: **σ = {sigma}** píxeles")
    usar_fijo = st.toggle("Usar el porcentaje fijo del cuaderno 10 (mayor F1)", value=True)
    if usar_fijo:
        porc = porcentaje_de[modelo]
        st.write(f"Se marca el **{porc:g} %** de píxeles con mayor puntaje de cada foto")
    else:
        porc = st.slider("% de píxeles marcados en cada foto", 0.1, 10.0, porcentaje_de[modelo], 0.1)
    st.divider()
    orden = st.radio("Ordenar fotos por", ["número", "F1 (mejor primero)", "F1 (peor primero)"])
    met = metricas_todas(modelo, porc, sigma)
    if orden != "número":
        met_ord = met.sort_values("F1", ascending=orden.endswith("peor primero)"))
    else:
        met_ord = met
    numero = st.selectbox("Foto", list(met_ord["foto"]),
                          format_func=lambda n: f"{n} · {tabla.loc[n, 'lugar']} · F1 {met.set_index('foto').loc[n, 'F1']:.3f}")

pestanas = st.tabs(["Una foto", "Comparar empatados", "Todas las fotos", "Resumen de modelos", "Imágenes nuevas"])

# --- Una foto --------------------------------------------------------------
with pestanas[0]:
    rgb = foto(numero, tabla.loc[numero, "foto"])
    m, v = referencia(numero)
    mapa = mapa_modelo(modelo, numero, sigma)
    pred = marcar(mapa, v, porc)
    r = metricas(mapa, m, v, porc)
    cols = st.columns(6)
    for c, (k, val) in zip(cols, r.items()):
        c.metric(k, f"{val:.3f}" if k != "% marcado" else f"{val:.2f} %")
    st.caption(f"Foto {numero} · lugar {tabla.loc[numero, 'lugar']} · pliegue {int(tabla.loc[numero, 'pliegue'])} · "
               f"la iguana ocupa {100 * m[v].mean():.2f} % de los píxeles válidos")
    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Foto (512 × 384)", width="stretch")
    c2.image(m.astype(np.uint8) * 255, caption="Máscara de referencia", width="stretch")
    c3.image(color_puntaje(mapa, v), caption=f"Puntaje suavizado (σ = {sigma}; claro = más probable iguana)",
             width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.image(pred.astype(np.uint8) * 255, caption=f"Píxeles clasificados como iguana ({porc:g} % más alto)",
             width="stretch")
    c2.image(color_errores(rgb, m, pred), caption="Verde: acierto · Rojo: falso positivo · Azul: iguana no marcada",
             width="stretch")
    sup = rgb.copy()
    sup[pred] = (0.5 * sup[pred] + [127, 0, 0]).astype(np.uint8)
    c3.image(sup, caption="Marcado sobre la foto", width="stretch")

# --- Comparar empatados ----------------------------------------------------
with pestanas[1]:
    st.write(f"Foto **{numero}**, cada modelo con **su** σ y **su** porcentaje fijo del cuaderno 10.")
    rgb = foto(numero, tabla.loc[numero, "foto"])
    m, v = referencia(numero)
    cols = st.columns(len(empatados))
    for c, mod in zip(cols, empatados["modelo"]):
        mp = mapa_modelo(mod, numero, sigma_de[mod])
        q = porcentaje_de[mod]
        pr = marcar(mp, v, q)
        rr = metricas(mp, m, v, q)
        c.markdown(f"**{mod}**" + (" ★" if mod == sel["modelo"] else ""))
        c.image(color_puntaje(mp, v), width="stretch")
        c.image(color_errores(rgb, m, pr), width="stretch")
        c.caption(f"{q:g} % · AUC {rr['AUC-ROC']:.3f} · F1 {rr['F1']:.3f} · sens. {rr['Sensibilidad']:.2f} · prec. {rr['Precisión']:.2f}")
    st.caption("Arriba: puntaje. Abajo: verde acierto, rojo falso positivo, azul iguana no marcada.")

# --- Todas las fotos -------------------------------------------------------
with pestanas[2]:
    st.write(f"**{modelo}** con σ = {sigma} y el {porc:g} % más alto de cada foto: métricas de cada foto de desarrollo.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC-ROC media por foto", f"{met['AUC-ROC'].mean():.3f}")
    c2.metric("F1 media por foto", f"{met['F1'].mean():.3f}")
    c3.metric("Fotos con F1 > 0.2", int((met["F1"] > 0.2).sum()))
    c4.metric("Fotos donde lo marcado toca la iguana", f"{int(met['toca_iguana'].sum())} de {len(met)}")
    st.bar_chart(met.groupby("lugar")["F1"].mean().sort_values(), horizontal=True)
    st.dataframe(met.round(3), width="stretch", hide_index=True)

# --- Resumen ---------------------------------------------------------------
with pestanas[3]:
    st.write(f"Regla de un error estándar: límite = {sel['limite_un_ee']:.4f}. "
             f"Mayor AUC media: **{sel['mayor_auc_media']}**. Elegido (el más simple de los empatados): **{sel['modelo']}**.")
    cols = ["modelo", "sigma", "auc_roc_sin_suavizar", "auc_roc_media", "auc_roc_de", "auc_roc_ee", "empatado",
            "pr_auc_media", "porcentaje", "f1", "f1_umbral_fijo", "sensibilidad", "precision", "fotos_toca_iguana", "params"]
    st.dataframe(comp[cols].round(4), width="stretch", hide_index=True)
    st.caption("auc_roc_media, pr_auc_media, f1, sensibilidad y precisión son con el puntaje suavizado (σ); "
               "f1, sensibilidad y precisión cuentan todos los píxeles de las 129 fotos juntos. "
               "f1_umbral_fijo es el F1 con un umbral fijo, como comparación.")
    for archivo, texto in [("suavizado_auc.png", "Efecto del suavizado"), ("regla_decision.png", "Porcentaje por foto frente a umbral fijo"),
                           ("tamano_oclusion.png", "F1 según tamaño de la iguana y oclusión"),
                           ("comparacion_auc.png", "AUC-ROC y PR-AUC"), ("auc_por_pliegue.png", "AUC-ROC por pliegue"),
                           ("curvas_roc_pr.png", "Curvas ROC y precisión-sensibilidad")]:
        if (CARPETA_COMP / archivo).exists():
            st.image(str(CARPETA_COMP / archivo), caption=texto)

# --- Imágenes nuevas --------------------------------------------------------
with pestanas[4]:
    st.write("Fotos que **no son del dataset BIOS** y no tienen máscara: no hay métricas, solo se ve qué marca "
             "el modelo. Los modelos se entrenaron con las 129 fotos de desarrollo (`entrenar_modelos_app.py`). "
             "Las fotos que no son 4:3 se completan con franjas negras, que quedan fuera como píxeles no válidos.")
    faltan = [m for m in empatados["modelo"] if not hay_modelo_app(m)]
    if faltan:
        st.warning(f"Faltan modelos entrenados: {', '.join(faltan)}. Ejecuta `python entrenar_modelos_app.py`.")

    disponibles = {}
    for p in sorted(F.RUTA_IMAGENES_NUEVAS.iterdir()) if F.RUTA_IMAGENES_NUEVAS.exists() else []:
        if p.suffix.lower() in EXT:
            disponibles[p.name] = CACHE_NUEVAS / f"{p.stem}.npz"
    for npz in sorted((CACHE_NUEVAS / "subidas").glob("*.npz")):
        disponibles[f"(subida) {npz.stem}"] = npz

    with st.expander("Subir otra foto (calcular PyRadiomics tarda unos 15 minutos en CPU)"):
        archivo = st.file_uploader("Foto", type=[e[1:] for e in EXT])
        if archivo is not None:
            datos_img = archivo.getvalue()
            clave = hashlib.md5(datos_img).hexdigest()[:10]
            nombre = f"{Path(archivo.name).stem}_{clave}"
            destino = CACHE_NUEVAS / "subidas" / f"{nombre}.npz"
            if destino.exists():
                st.success("Esta foto ya está calculada: elígela en la lista de abajo.")
            elif st.button("Calcular características"):
                temporal = CACHE_NUEVAS / "subidas" / f"{nombre}{Path(archivo.name).suffix.lower()}"
                temporal.parent.mkdir(parents=True, exist_ok=True)
                temporal.write_bytes(datos_img)
                with st.spinner("Calculando las 282 características por píxel (≈15 min)…"):
                    F.caracteristicas_archivo(temporal, destino)
                temporal.unlink()
                st.success("Listo.")
                st.rerun()

    listas = {k: v for k, v in disponibles.items() if v.exists()}
    pendientes = [k for k, v in disponibles.items() if not v.exists()]
    if pendientes:
        st.info(f"Sin características todavía: {', '.join(pendientes)}.")
    if listas and not faltan:
        nombre = st.selectbox("Imagen", list(listas))
        npz = listas[nombre]
        comparar = st.toggle(f"Ver los {len(empatados)} modelos empatados a la vez", value=False)
        if not comparar:
            rgb, v, mapa = predecir_nueva(modelo, str(npz), sigma, npz.stat().st_mtime)
            pred = marcar(mapa, v, porc)
            st.caption(f"{modelo} · σ = {sigma} · se marca el {porc:g} % de píxeles con mayor puntaje de la foto "
                       f"(en las fotos BIOS la iguana ocupa ~1 %). Lo marcado es lo que el modelo considera más "
                       f"parecido a iguana en esta foto, no una garantía de que sea iguana.")
            c1, c2 = st.columns(2)
            c1.image(rgb, caption="Foto (llevada a 4:3 y 512 × 384)", width="stretch")
            c2.image(color_puntaje(mapa, v), caption="Puntaje (claro = más probable iguana)", width="stretch")
            c1, c2 = st.columns(2)
            c1.image(pred.astype(np.uint8) * 255, caption=f"Píxeles clasificados como iguana (blanco, {porc:g} % más alto)",
                     width="stretch")
            sup = rgb.copy()
            sup[pred] = [255, 0, 0]
            c2.image(sup, caption="Máscara sobre la foto (rojo)", width="stretch")
        else:
            cols = st.columns(len(empatados))
            for c, mod in zip(cols, empatados["modelo"]):
                rgb, v, mp = predecir_nueva(mod, str(npz), sigma_de[mod], npz.stat().st_mtime)
                pr = marcar(mp, v, porcentaje_de[mod])
                sup = rgb.copy()
                sup[pr] = [255, 0, 0]
                c.markdown(f"**{mod}**" + (" ★" if mod == sel["modelo"] else ""))
                c.image(color_puntaje(mp, v), width="stretch")
                c.image(pr.astype(np.uint8) * 255, width="stretch")
                c.image(sup, width="stretch")
                c.caption(f"σ = {sigma_de[mod]} · {porcentaje_de[mod]:g} % más alto")
            st.caption("Fila 1: puntaje suavizado. Fila 2: píxeles clasificados como iguana (blanco). "
                       "Fila 3: los mismos píxeles sobre la foto (rojo).")
