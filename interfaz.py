"""IguanaSeg: comparar los modelos empatados del cuaderno 10.

Ejecutar:  streamlit run interfaz.py

Muestra los puntajes FUERA DE PLIEGUE de las 129 fotos de desarrollo: cada foto la puntuó un modelo
entrenado sin su lugar (validación cruzada por lugar). Las 19 fotos de prueba no se usan aquí.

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
def leer_comparacion():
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
def referencia(numero):
    mv = np.load(F.RUTA_CARACT / f"{numero}_mascaras.npz")
    return mv["mascara"], mv["valido"]


@st.cache_data
def foto(numero, ruta):
    rgb, _ = F.preparar_imagen(Image.open(ruta))
    return rgb


def metricas(mapa, m, v, umbral):
    p, y = mapa[v], m[v]
    pred = p >= umbral
    tp = int((pred & y).sum())
    return {"AUC-ROC": F.auc_roc(y.astype(int), p), "PR-AUC": F.pr_auc(y.astype(int), p),
            "IoU": F.iou(pred, y), "Sensibilidad": tp / max(int(y.sum()), 1),
            "Precisión": tp / int(pred.sum()) if pred.sum() else 0.0,
            "% marcado": 100 * pred.mean()}


@st.cache_data(show_spinner="Calculando métricas de las 129 fotos…")
def metricas_todas(modelo, umbral):
    z = puntajes(modelo)
    filas = []
    for n, r in leer_tabla().iterrows():
        m, v = referencia(n)
        filas.append({"foto": n, "lugar": r["lugar"], "pliegue": int(r["pliegue"]), **metricas(z[n], m, v, umbral)})
    return pd.DataFrame(filas)


@st.cache_data
def rango(modelo):
    """Mínimo y máximo de los puntajes del modelo (el SVM no da probabilidades sino distancias)."""
    z = puntajes(modelo)
    mins, maxs = zip(*[(np.nanmin(z[n]), np.nanmax(z[n])) for n in z.files])
    return float(min(mins)), float(max(maxs))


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
def predecir_nueva(modelo, ruta_npz, _marca):
    z = np.load(ruta_npz)
    return z["rgb"], z["valido"], F.predecir_mapa(modelo_app(modelo), z["X"], z["valido"])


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
comp, sel = leer_comparacion()
tabla = leer_tabla()
empatados = comp[comp["empatado"]].sort_values("auc_roc_media", ascending=False)
umbral_fijo = dict(zip(comp["modelo"], comp["umbral"]))

st.title("IguanaSeg · modelos empatados")
st.caption("Predicciones fuera de pliegue en las 129 fotos de desarrollo (validación cruzada por lugar): "
           "cada foto la puntuó un modelo que no vio su lugar al entrenar. Las fotos de prueba no se usan aquí.")

with st.sidebar:
    st.header("Opciones")
    etiqueta = {m: f"{m}  ★ elegido" if m == sel["modelo"] else m for m in empatados["modelo"]}
    modelo = st.selectbox("Modelo (empatados por la regla de 1 EE)", list(empatados["modelo"]),
                          index=list(empatados["modelo"]).index(sel["modelo"]), format_func=etiqueta.get)
    lo, hi = rango(modelo)
    usar_fijo = st.toggle("Usar el umbral fijo del cuaderno 10", value=True)
    if usar_fijo:
        umbral = umbral_fijo[modelo]
        st.write(f"Umbral: **{umbral:.4f}**")
    else:
        umbral = st.slider("Umbral", lo, hi, float(umbral_fijo[modelo]), (hi - lo) / 500, format="%.4f")
    st.divider()
    orden = st.radio("Ordenar fotos por", ["número", "IoU (mejor primero)", "IoU (peor primero)"])
    met = metricas_todas(modelo, umbral)
    if orden != "número":
        met_ord = met.sort_values("IoU", ascending=orden.endswith("peor primero)"))
    else:
        met_ord = met
    numero = st.selectbox("Foto", list(met_ord["foto"]),
                          format_func=lambda n: f"{n} · {tabla.loc[n, 'lugar']} · IoU {met.set_index('foto').loc[n, 'IoU']:.3f}")

pestanas = st.tabs(["Una foto", "Comparar empatados", "Todas las fotos", "Resumen de modelos", "Imágenes nuevas"])

# --- Una foto --------------------------------------------------------------
with pestanas[0]:
    rgb = foto(numero, tabla.loc[numero, "foto"])
    m, v = referencia(numero)
    mapa = puntajes(modelo)[numero]
    pred = (mapa >= umbral) & v
    r = metricas(mapa, m, v, umbral)
    cols = st.columns(6)
    for c, (k, val) in zip(cols, r.items()):
        c.metric(k, f"{val:.3f}" if k != "% marcado" else f"{val:.2f} %")
    st.caption(f"Foto {numero} · lugar {tabla.loc[numero, 'lugar']} · pliegue {int(tabla.loc[numero, 'pliegue'])} · "
               f"la iguana ocupa {100 * m[v].mean():.2f} % de los píxeles válidos")
    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Foto (512 × 384)", width="stretch")
    c2.image(m.astype(np.uint8) * 255, caption="Máscara de referencia", width="stretch")
    c3.image(color_puntaje(mapa, v), caption="Puntaje del modelo (claro = más probable iguana)", width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.image(pred.astype(np.uint8) * 255, caption=f"Máscara predicha (umbral {umbral:.4f})", width="stretch")
    c2.image(color_errores(rgb, m, pred), caption="Verde: acierto · Rojo: falso positivo · Azul: iguana no marcada",
             width="stretch")
    sup = rgb.copy()
    sup[pred] = (0.5 * sup[pred] + [127, 0, 0]).astype(np.uint8)
    c3.image(sup, caption="Marcado sobre la foto", width="stretch")

# --- Comparar empatados ----------------------------------------------------
with pestanas[1]:
    st.write(f"Foto **{numero}**, cada modelo con **su** umbral fijo del cuaderno 10.")
    rgb = foto(numero, tabla.loc[numero, "foto"])
    m, v = referencia(numero)
    cols = st.columns(len(empatados))
    for c, mod in zip(cols, empatados["modelo"]):
        mp = puntajes(mod)[numero]
        u = umbral_fijo[mod]
        pr = (mp >= u) & v
        rr = metricas(mp, m, v, u)
        c.markdown(f"**{mod}**" + (" ★" if mod == sel["modelo"] else ""))
        c.image(color_puntaje(mp, v), width="stretch")
        c.image(color_errores(rgb, m, pr), width="stretch")
        c.caption(f"AUC {rr['AUC-ROC']:.3f} · IoU {rr['IoU']:.3f} · sens. {rr['Sensibilidad']:.2f} · prec. {rr['Precisión']:.2f}")
    st.caption("Arriba: puntaje. Abajo: verde acierto, rojo falso positivo, azul iguana no marcada.")

# --- Todas las fotos -------------------------------------------------------
with pestanas[2]:
    st.write(f"**{modelo}** con umbral {umbral:.4f}: métricas de cada foto de desarrollo.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("IoU media", f"{met['IoU'].mean():.3f}")
    c2.metric("IoU mediana", f"{met['IoU'].median():.3f}")
    c3.metric("Fotos con IoU > 0.3", int((met["IoU"] > 0.3).sum()))
    c4.metric("Fotos con IoU = 0", int((met["IoU"] == 0).sum()))
    st.bar_chart(met.groupby("lugar")["IoU"].mean().sort_values(), horizontal=True)
    st.dataframe(met.round(3), width="stretch", hide_index=True)

# --- Resumen ---------------------------------------------------------------
with pestanas[3]:
    st.write(f"Regla de un error estándar: límite = {sel['limite_un_ee']:.4f}. "
             f"Mayor AUC media: **{sel['mayor_auc_media']}**. Elegido (el más simple de los empatados): **{sel['modelo']}**.")
    cols = ["modelo", "auc_roc_media", "auc_roc_de", "auc_roc_ee", "empatado", "pr_auc_media", "umbral",
            "iou_media", "sensibilidad_media", "precision_media", "params"]
    st.dataframe(comp[cols].round(4), width="stretch", hide_index=True)
    for archivo, texto in [("comparacion_auc.png", "AUC-ROC y PR-AUC"), ("auc_por_pliegue.png", "AUC-ROC por pliegue"),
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
        comparar = st.toggle("Ver los 5 modelos empatados a la vez", value=False)
        if not comparar:
            rgb, v, mapa = predecir_nueva(modelo, str(npz), npz.stat().st_mtime)
            pred = (mapa >= umbral) & v
            st.caption(f"{modelo} · umbral {umbral:.4f} · marcado como iguana: {100 * pred.sum() / v.sum():.2f} % "
                       f"de los píxeles válidos (en las fotos BIOS la iguana ocupa ~1 %)")
            c1, c2 = st.columns(2)
            c1.image(rgb, caption="Foto (llevada a 4:3 y 512 × 384)", width="stretch")
            c2.image(color_puntaje(mapa, v), caption="Puntaje (claro = más probable iguana)", width="stretch")
            c1, c2 = st.columns(2)
            c1.image(pred.astype(np.uint8) * 255, caption=f"Máscara predicha (blanco = iguana, umbral {umbral:.4f})",
                     width="stretch")
            sup = rgb.copy()
            sup[pred] = [255, 0, 0]
            c2.image(sup, caption="Máscara sobre la foto (rojo)", width="stretch")
        else:
            cols = st.columns(len(empatados))
            for c, mod in zip(cols, empatados["modelo"]):
                rgb, v, mp = predecir_nueva(mod, str(npz), npz.stat().st_mtime)
                pr = (mp >= umbral_fijo[mod]) & v
                sup = rgb.copy()
                sup[pr] = [255, 0, 0]
                c.markdown(f"**{mod}**" + (" ★" if mod == sel["modelo"] else ""))
                c.image(color_puntaje(mp, v), width="stretch")
                c.image(pr.astype(np.uint8) * 255, width="stretch")
                c.image(sup, width="stretch")
                c.caption(f"umbral fijo {umbral_fijo[mod]:.4f} · marcado {100 * pr.sum() / v.sum():.2f} %")
            st.caption("Fila 1: puntaje. Fila 2: máscara predicha (blanco = iguana). Fila 3: máscara sobre la foto (rojo).")
