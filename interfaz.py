"""Interfaz para probar el modelo final de segmentación de iguanas.

Ejecutar (con el entorno de Miniconda iguanas-ml):
    conda activate iguanas-ml
    streamlit run interfaz.py

Usa BIOS_resultados/modelo_final.joblib (fase B del cuaderno 03).
- Fotos de desarrollo: siempre disponibles, con su máscara humana.
- Fotos de prueba: solo después de la prueba final (prueba_final/registro.json), para no mirarlas antes.
- Imagen propia: cualquier foto; se lleva a la resolución con la que se entrenó el modelo
  (512x384, guardada en config_final.json).
  Se compara con catalogo.csv (¿ya está en el dataset? ¿en qué partición?) y se puede guardar
  con su máscara predicha en BIOS_subidas/ (zona de subidas del datalake).
"""
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import funciones as F

st.set_page_config(page_title="Segmentación de iguanas", layout="wide")
st.title("Segmentación de iguanas camufladas")


@st.cache_resource
def cargar_paquete():
    return joblib.load(F.MODELO_FINAL)


@st.cache_data
def cargar_tabla():
    try:
        return F.cargar_tabla()
    except AssertionError:
        return None


@st.cache_data
def cargar_catalogo():
    return F.cargar_catalogo()


# En un Space de Hugging Face el disco es temporal y la demo es pública: no se guardan subidas
EN_SPACE = bool(os.environ.get("SPACE_ID"))


@st.cache_data(max_entries=8)
def procesar(contenido: bytes):
    """Bytes de una imagen -> rgb a la resolución del modelo, máscara de validez y las 45 entradas."""
    rgb, valido = F.preparar_imagen(Image.open(io.BytesIO(contenido)))
    return rgb, valido, F.entradas(rgb)


@st.cache_data(max_entries=16)
def probabilidad(_modelo, clave_modelo, contenido: bytes):
    rgb, valido, x = procesar(contenido)
    return F.mapa_probabilidad(_modelo, x, valido)


if not F.MODELO_FINAL.exists():
    st.error("No existe BIOS_resultados/modelo_final.joblib. Ejecuta la fase B del cuaderno "
             "03_prueba_final.ipynb para entrenar el modelo final.")
    st.stop()

paquete = cargar_paquete()
config = paquete["config"]
# La foto se prepara igual que en el entrenamiento (resolución y filtros de config_final.json)
F.configurar(resolucion=config.get("resolucion", F.RESOLUCION),
             escalar_filtros=config.get("filtros_escalados", F.ESCALAR_FILTROS))
modelos = {f"{config['modelo']} (elegido)": (paquete["modelo"], config["umbral"])}
for nombre, m in paquete["comparadores"].items():
    modelos[nombre] = (m, config["comparadores"][nombre]["umbral"])
prueba_hecha = F.REGISTRO_PRUEBA.exists()

# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Imagen")
    tabla = cargar_tabla()       # None si no está el dataset (por ejemplo, en Hugging Face)
    origen = st.radio("Origen", ["Foto del dataset", "Subir imagen"] if tabla is not None else ["Subir imagen"])
    contenido, verdad, titulo = None, None, ""
    if origen == "Foto del dataset":
        if tabla is None:
            st.warning("No encontré BIOS_por_escenas/. Ejecuta el cuaderno 01.")
        else:
            conjuntos = ["desarrollo"] + (["prueba"] if prueba_hecha else [])
            disponibles = tabla[tabla["conjunto"].isin(conjuntos)]
            if not prueba_hecha:
                st.caption("Las 19 fotos de prueba se habilitan después de la prueba final (cuaderno 03).")
            n = st.selectbox("Foto", disponibles.index,
                             format_func=lambda k: f"{k} · {tabla.loc[k, 'escena']} · {tabla.loc[k, 'conjunto']}")
            with open(tabla.loc[n, "foto"], "rb") as f:
                contenido = f.read()
            verdad = F.leer_mascara(tabla.loc[n, "mascara"])
            titulo = f"Foto {n} ({tabla.loc[n, 'escena']}, {tabla.loc[n, 'conjunto']})"
            if tabla.loc[n, "conjunto"] == "desarrollo":
                st.caption("Ojo: el modelo final se entrenó con las fotos de desarrollo, "
                           "así que en ellas el resultado es optimista.")
    else:
        archivo = st.file_uploader("Imagen (jpg o png)", type=["jpg", "jpeg", "png"])
        if archivo is not None:
            contenido = archivo.getvalue()
            titulo = archivo.name
        archivo_gt = st.file_uploader("Máscara humana (opcional, blanco = iguana)", type=["png", "jpg"])
        if archivo_gt is not None:
            verdad = np.array(Image.open(archivo_gt).convert("L")) > 127

    st.header("Modelo")
    nombre_modelo = st.selectbox("Modelo", list(modelos))
    modelo, umbral_cv = modelos[nombre_modelo]
    umbral = st.slider("Umbral de probabilidad", 0.0, 1.0, float(umbral_cv), 0.01,
                       help=f"El umbral elegido en la validación cruzada es {umbral_cv:.2f}")
    lim = config.get("limpieza") or {"umbral": umbral_cv, "area_min": "mayor"}
    usar_limpieza = st.checkbox("Limpiar la máscara", value=bool(config.get("limpieza")) and "elegido" in nombre_modelo)
    areas = [str(a) for a in F.AREAS_LIMPIEZA]
    area_min = st.selectbox("Área mínima de mancha (px)", areas, index=areas.index(str(lim["area_min"])),
                            disabled=not usar_limpieza, help="'mayor' = solo la mancha más grande")
    st.caption(f"Validación cruzada del elegido: IoU {config['cv']['iou_media']:.3f} ± {config['cv']['iou_desv']:.3f}")

# ---------------------------------------------------------------- resultado
if contenido is None:
    st.info("Elige una foto del dataset o sube una imagen en la barra lateral.")
    st.stop()

with st.spinner("Calculando entradas y probabilidades..."):
    rgb, valido, _ = procesar(contenido)
    mapa = probabilidad(modelo, nombre_modelo, contenido)
if verdad is not None and verdad.shape != valido.shape:      # la máscara se lleva al tamaño de la foto
    verdad = np.array(Image.fromarray(verdad).resize((valido.shape[1], valido.shape[0]), Image.NEAREST))

limpieza = {"umbral": umbral, "area_min": area_min if area_min == "mayor" else int(area_min)} if usar_limpieza else None
pred = F.segmentar(mapa, valido, umbral, limpieza)

st.subheader(titulo)
col1, col2, col3 = st.columns(3)
col1.image(F.superponer(rgb, None, verdad), caption="Foto" + (" (verdad en verde)" if verdad is not None else ""),
           width="stretch")
col2.image((np.clip(mapa, 0, 1) * 255).astype(np.uint8), caption="Probabilidad de iguana (blanco = alta)",
           width="stretch")
col3.image(F.superponer(rgb, pred, verdad), caption="Predicción en rojo", width="stretch")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Píxeles marcados", f"{int(pred.sum()):,}")
c2.metric("% de la imagen", f"{100 * pred[valido].mean():.2f} %")
if verdad is not None:
    c3.metric("IoU", f"{F.iou(pred[valido], verdad[valido]):.3f}")
    c4.metric("Dice", f"{F.dice(pred[valido], verdad[valido]):.3f}")
if (~valido).any():
    st.caption(f"Se excluyeron {int((~valido).sum()):,} píxeles de bordes negros (máscara de validez).")

buffer = io.BytesIO()
Image.fromarray((pred * 255).astype(np.uint8)).save(buffer, format="PNG")
st.download_button(f"Descargar máscara (PNG {pred.shape[1]}×{pred.shape[0]})", buffer.getvalue(),
                   file_name="mascara_iguana.png")

# ---------------------------------------------------------------- datalake
if origen == "Subir imagen":
    st.subheader("Datalake")
    busqueda = F.buscar_en_catalogo(contenido, cargar_catalogo())
    if busqueda["tipo"] == "nueva":
        texto = "La foto **no está en el dataset**"
        if "foto_parecida" in busqueda:
            texto += (f" (la más parecida es la {busqueda['foto_parecida']}, lugar {busqueda['lugar']}, "
                      f"con {busqueda['distancia']} de 256 bits distintos)")
        st.success(texto + ". Es una evaluación independiente del entrenamiento.")
    else:
        st.warning(f"Esta foto ya está en el dataset ({busqueda['tipo']}): foto {busqueda['foto_parecida']}, "
                   f"lugar {busqueda['lugar']}, partición {busqueda['particion']}. "
                   + ("El modelo la vio al entrenar, así que el resultado es optimista."
                      if busqueda["particion"] != "test" else
                      "Es una foto de prueba: no la uses para ajustar nada antes de la prueba final."))
    st.caption(f"md5 {busqueda['md5']}")

    if EN_SPACE:
        st.caption("En la demo pública no se guardan las fotos subidas.")
    elif st.button("Guardar foto y máscara en BIOS_subidas/"):
        ajustes = {"modelo": nombre_modelo, "experimento": config["experimento"], "umbral": umbral,
                   "limpieza": json.dumps(limpieza) if limpieza else "",
                   "fecha_modelo": paquete.get("fecha_entrenamiento", "")}
        fila = F.guardar_subida(contenido, titulo, pred, busqueda, ajustes)
        st.success(f"Guardada como {fila['imagen']} (lugar: {fila['lugar']}).")

    subidas = F.cargar_subidas()
    if not subidas.empty:
        with st.expander(f"Fotos guardadas en BIOS_subidas/ ({len(subidas)})"):
            st.dataframe(subidas[["fecha", "archivo_original", "coincidencia", "lugar", "pct_iguana",
                                  "modelo", "umbral"]])

if prueba_hecha:
    with st.expander("Resultados de la prueba final"):
        st.dataframe(pd.read_csv(F.RUTA_PRUEBA / "resumen.csv", index_col=0).round(3))
