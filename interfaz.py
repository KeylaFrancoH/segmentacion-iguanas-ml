"""IguanaSeg: interfaz para probar el modelo final de segmentación de iguanas.

Ejecutar (con el entorno de Miniconda iguanas-ml):
    conda activate iguanas-ml
    streamlit run interfaz.py

Usa BIOS_resultados/modelo_final.joblib (fase B del cuaderno 03). Tres páginas:
- Inicio: galería de ejemplos (fotos de desarrollo), fotos de prueba (solo tras la fase C) o imagen propia;
  al elegirla se segmenta.
  Las fotos de la galería se muestran con la predicción de la validación cruzada (mapas_val.npz: un modelo que
  no vio su lugar); las imágenes subidas, con el modelo final.
  Además de la máscara (la mancha más grande) se dibujan las 3 zonas candidatas más grandes, numeradas;
  en las fotos del dataset se muestra al lado la máscara humana en rojo para comparar.
- Segmentar imagen: análisis detallado. Elegir modelo, umbral y limpieza; mapa de probabilidad;
  IoU y Dice contra la máscara humana; para imágenes propias, búsqueda en catalogo.csv y guardado
  en BIOS_subidas/ (zona de subidas del datalake).
- Información del modelo: cómo funciona, métricas de validación y limitaciones.
Las fotos de prueba solo aparecen después de la prueba final (prueba_final/registro.json).
Toda imagen se lleva a la resolución con la que se entrenó el modelo (512x384, config_final.json).
"""
import base64
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from scipy import ndimage

import funciones as F

st.set_page_config(page_title="IguanaSeg · Segmentación de iguanas", page_icon="🦎", layout="wide",
                   initial_sidebar_state="collapsed")

# En un Space de Hugging Face el disco es temporal y la demo es pública: no se guardan subidas
EN_SPACE = bool(os.environ.get("SPACE_ID"))
# Fotos de la galería: de lugares distintos (conjunto de desarrollo; se muestran con la predicción de la VC)
GALERIA = ["073", "152", "104", "107", "169", "029"]   # 5 aciertos y 1 acierto parcial (029)
FOTO_PORTADA = "109"

# ---------------------------------------------------------------- estilo
VERDE_OSCURO, VERDE, VERDE_CLARO, FONDO = "#1d4429", "#2b6a3d", "#e8f1ea", "#f4f6f3"
ICONOS = {
    "inicio": '<path d="M3 10.5 12 3l9 7.5V21h-6v-6H9v6H3z"/>',
    "imagen": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="m21 16-5-5-9 9"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    "barras": '<path d="M5 20V12M12 20V5M19 20v-9"/>',
    "subir": '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
}


def icono(nombre, tam=22, color="currentColor"):
    return (f'<svg width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONOS[nombre]}</svg>')


def a_base64(img, calidad=85):
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=calidad)
    return base64.b64encode(buffer.getvalue()).decode()


st.markdown(f"""
<style>
  header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"] {{ display: none; }}
  .stApp {{ background: {FONDO}; }}
  .block-container {{ padding-top: 0 !important; padding-bottom: 2rem; max-width: 1400px; }}
  .barra, .portada {{ width: 100vw; margin-left: calc(50% - 50vw); padding-left: max(2rem, calc(50vw - 640px));
                     padding-right: max(2rem, calc(50vw - 640px)); box-sizing: border-box; }}
  .barra {{ background: {VERDE_OSCURO}; margin-top: -1rem; margin-bottom: 1.6rem; padding-top: .7rem; padding-bottom: .7rem; display: flex;
           align-items: center; justify-content: space-between; }}
  .marca {{ color: white; font-size: 1.7rem; font-weight: 800; display: flex; align-items: center; gap: .6rem; }}
  .marca span.logo {{ font-size: 2.1rem; }}
  .nav {{ display: flex; gap: .6rem; }}
  .nav a {{ color: white !important; text-decoration: none !important; font-weight: 600; padding: .55rem 1.1rem;
           border-radius: 10px; display: flex; align-items: center; gap: .5rem; }}
  .nav a:hover {{ background: rgba(255,255,255,.08); }}
  .nav a.activa {{ background: {VERDE}; }}
  .portada {{ margin-top: -1.6rem; margin-bottom: 1.6rem; padding-top: 2.6rem; padding-bottom: 2.6rem; min-height: 230px; background-size: cover;
             background-position: center 60%; color: white; }}
  .portada h1 {{ color: white; font-size: 2.6rem; font-weight: 800; line-height: 1.15; margin: 0 0 .8rem; padding: 0; }}
  .portada p {{ font-size: 1.15rem; max-width: 620px; margin: 0; opacity: .95; }}
  .titulo-tarjeta {{ display: flex; align-items: center; gap: .7rem; font-size: 1.45rem; font-weight: 700;
                    color: #1b2a1f; margin: .2rem 0 1rem; }}
  .st-key-tarjeta_sel, .st-key-tarjeta_res, .st-key-tarjeta_info, .st-key-tarjeta_ctrl {{
      background: white; border: 1px solid #e3e8e1; border-radius: 16px; padding: 1.4rem 1.5rem;
      box-shadow: 0 1px 3px rgba(0,0,0,.04); }}
  .miniatura {{ width: 100%; aspect-ratio: 4/3; object-fit: cover; border-radius: 10px; border: 3px solid transparent;
               display: block; }}
  .miniatura.elegida {{ border-color: #3fa35b; }}
  .marco {{ position: relative; }}
  .marco .check {{ position: absolute; top: 8px; right: 8px; background: white; color: {VERDE}; border-radius: 50%;
                  width: 26px; height: 26px; display: flex; align-items: center; justify-content: center;
                  font-weight: 900; font-size: 15px; }}
  .etiqueta {{ text-align: center; margin-top: .5rem; }}
  .etiqueta span {{ background: #eef1ec; border-radius: 8px; padding: .3rem .9rem; font-size: .9rem; color: #2b2b2b; }}
  .estado {{ background: {VERDE_CLARO}; border-radius: 12px; padding: 1rem 1.2rem; display: flex; gap: .9rem;
            align-items: center; }}
  .estado .ok {{ background: {VERDE}; color: white; border-radius: 50%; min-width: 38px; height: 38px; display: flex;
                align-items: center; justify-content: center; font-size: 1.3rem; font-weight: 900; }}
  .estado.aviso {{ background: #fff6e0; }}
  .estado.aviso .ok {{ background: #b7791f; }}
  .estado b {{ font-size: 1.05rem; }}
  .vacio {{ border: 2px dashed #d5ddd3; border-radius: 12px; padding: 3rem 1rem; text-align: center; color: #6b776d; }}
  .cifra {{ background: {VERDE_CLARO}; border-radius: 12px; padding: 1rem 1.2rem; }}
  .cifra .v {{ font-size: 1.9rem; font-weight: 800; color: {VERDE_OSCURO}; }}
  .cifra .t {{ color: #4d5a50; font-size: .9rem; }}
  div.stButton > button[kind="primary"], div.stDownloadButton > button {{
      background: {VERDE_OSCURO}; border: 1px solid {VERDE_OSCURO}; color: white; border-radius: 10px;
      font-weight: 600; padding: .65rem 1rem; font-size: 1.05rem; }}
  div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button:hover {{
      background: {VERDE}; border-color: {VERDE}; color: white; }}
  div.stButton > button[kind="secondary"] {{ border-radius: 10px; border: 1px solid {VERDE_OSCURO};
      color: {VERDE_OSCURO}; font-weight: 600; font-size: 1.05rem; padding: .6rem 1rem; }}
  div.stButton > button[kind="primary"] p, div.stButton > button[kind="secondary"] p,
  div.stDownloadButton > button p {{ font-size: 1.05rem !important; font-weight: 600; }}
  div.stButton > button[kind="tertiary"] {{ color: {VERDE}; font-size: .85rem; }}
  /* miniaturas clicables: el botón cubre toda la foto */
  [class*="st-key-mini_"] {{ position: relative; gap: 0; }}
  [class*="st-key-mini_"] > .stElementContainer:has(.stButton) {{ position: absolute; inset: 0; z-index: 2;
      width: 100% !important; height: 100%; }}
  [class*="st-key-mini_"] .stButton {{ width: 100% !important; height: 100%; }}
  [class*="st-key-mini_"] .stButton button {{ width: 100% !important; height: 100%; min-height: 100%; background: transparent;
      border: none; padding: 0; cursor: pointer; }}
  [class*="st-key-mini_"] .stButton button p {{ display: none; }}
  [class*="st-key-mini_"]:hover .miniatura:not(.elegida) {{ border-color: #9fcfaa; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- datos y modelo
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


def abrir_subida(contenido: bytes):
    """Imagen subida, girada según su EXIF (las fotos de celular suelen venir de lado)."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(contenido))).convert("RGB")


@st.cache_data(max_entries=8)
def procesar(contenido: bytes, externa=False):
    """Bytes de una imagen -> rgb a la resolución del modelo, máscara de validez y las 45 entradas."""
    img = abrir_subida(contenido) if externa else Image.open(io.BytesIO(contenido))
    rgb, valido = F.preparar_imagen(img)
    return rgb, valido, F.entradas(rgb)


@st.cache_data(max_entries=16)
def probabilidad(_modelo, clave_modelo, contenido: bytes, externa=False):
    rgb, valido, x = procesar(contenido, externa)
    return F.mapa_probabilidad(_modelo, x, valido)


@st.cache_resource
def cargar_mapas_cv(experimento):
    """Mapas de probabilidad de la validación cruzada (cuaderno 02): cada foto de desarrollo la
    predijo un modelo entrenado sin su lugar. None si no están (por ejemplo, en Hugging Face)."""
    ruta = F.RUTA_SELECCION / experimento / "mapas_val.npz"
    return np.load(ruta) if ruta.exists() else None


def mapa_cv(n):
    mapas = cargar_mapas_cv(EXP_BASE)
    return mapas[n].astype(np.float32) / 255 if mapas is not None and n in mapas.files else None


@st.cache_data
def miniatura(ruta):
    img = Image.open(ruta).convert("RGB")
    img.thumbnail((360, 270))
    return a_base64(img)


@st.cache_data
def portada(ruta):
    """Franja de la portada: recorte horizontal de una foto del dataset, algo aclarada."""
    img = Image.open(ruta).convert("RGB")
    w, h = img.size
    img = img.crop((int(w * 0.03), int(h * 0.22), int(w * 0.95), int(h * 0.22) + int(w * 0.28)))   # sin franjas negras
    img.thumbnail((1600, 600))
    return a_base64(ImageEnhance.Brightness(img).enhance(1.6), 80)


def leer_bytes(ruta):
    with open(ruta, "rb") as f:
        return f.read()


def mascara_png(pred, tamano=None):
    """Máscara en PNG (blanco = posible iguana), al tamaño original de la foto si se da (ancho, alto)."""
    if tamano is not None:
        pred = F.a_tamano_original(pred, tamano)
    buffer = io.BytesIO()
    Image.fromarray((pred * 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def puntajes_png(mapa, tamano):
    """Mapa de puntajes en PNG de 8 bits (0 = fondo seguro, 255 = puntaje 1), al tamaño original."""
    buffer = io.BytesIO()
    Image.fromarray((np.clip(F.a_tamano_original(mapa, tamano), 0, 1) * 255).round().astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def tamano_original(contenido: bytes, externa=False):
    return (abrir_subida(contenido) if externa else Image.open(io.BytesIO(contenido))).size


def zonas_candidatas(mapa, valido, limpieza, k=3, area_min=0.001):
    """Las k manchas más grandes tras la misma limpieza del modelo (sin quedarse solo con la mayor).
    Devuelve una lista de máscaras ordenadas de mayor a menor; se descartan las de menos del 0.1 % de la foto.
    La zona 1 es exactamente la máscara que da el modelo; las zonas 2 y 3 son las que la limpieza descarta."""
    pred = F._morfologia(mapa >= limpieza["umbral"])
    etiquetas, n = ndimage.label(pred)
    if n == 0:
        return []
    tamanos = ndimage.sum(pred, etiquetas, range(1, n + 1))     # igual que F.limpiar: la zona 1 es su máscara
    orden = np.argsort(-tamanos)[:k]
    return [(etiquetas == i + 1) & valido for i in orden if tamanos[i] >= area_min * valido.sum()]


COLORES_ZONA = [(255, 214, 0), (0, 200, 255), (255, 90, 160)]     # amarillo, celeste, rosa


def dibujar_zonas(rgb, zonas):
    """Foto con cada zona sombreada, su contorno y un número en un recuadro."""
    base = Image.fromarray(rgb).convert("RGBA")
    capa = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dibujo = ImageDraw.Draw(capa)
    alto, ancho = rgb.shape[:2]
    grosor = max(2, ancho // 200)
    fuente = ImageFont.load_default(size=max(14, ancho // 22))
    for z, (zona, color) in enumerate(zip(zonas, COLORES_ZONA), start=1):
        sombra = np.zeros((alto, ancho, 4), np.uint8)
        sombra[zona] = (*color, 70)
        borde = zona & ~ndimage.binary_erosion(zona, iterations=grosor)
        sombra[borde] = (*color, 255)
        capa = Image.alpha_composite(capa, Image.fromarray(sombra))
        dibujo = ImageDraw.Draw(capa)
        filas, cols = np.nonzero(zona)
        x0, y0 = int(cols.min()), int(filas.min())
        caja = dibujo.textbbox((0, 0), str(z), font=fuente)
        lado = max(caja[2], caja[3]) + 10
        x, y = min(x0, ancho - lado), max(0, y0 - lado - 2) if y0 > lado else min(y0, alto - lado)
        dibujo.rectangle([x, y, x + lado, y + lado], fill=(*color, 255))
        dibujo.text((x + lado / 2, y + lado / 2), str(z), fill=(0, 0, 0, 255), font=fuente, anchor="mm")
    return np.asarray(Image.alpha_composite(base, capa).convert("RGB"))


def dibujar_contorno(rgb, mascara, color=(230, 30, 30)):
    """Foto con la máscara humana sombreada y su contorno en rojo (color que no usan las zonas)."""
    salida = rgb.astype(np.float32).copy()
    salida[mascara] = 0.65 * salida[mascara] + 0.35 * np.array(color)
    grosor = max(2, rgb.shape[1] // 200)
    salida[mascara & ~ndimage.binary_erosion(mascara, iterations=grosor)] = color
    return salida.astype(np.uint8)


if not F.MODELO_FINAL.exists():
    st.error("No existe BIOS_resultados/modelo_final.joblib. Ejecuta la fase B del cuaderno "
             "03_prueba_final.ipynb para entrenar el modelo final.")
    st.stop()

paquete = cargar_paquete()
config = paquete["config"]
# La foto se prepara igual que en el entrenamiento (resolución y filtros de config_final.json)
F.configurar(resolucion=config.get("resolucion", F.RESOLUCION),
             escalar_filtros=config.get("filtros_escalados", F.ESCALAR_FILTROS))
NOMBRE_ELEGIDO = f"{config['modelo']} (elegido)"
EXP_BASE = config.get("experimento", "").replace("+limpieza", "")    # el modelo sin limpieza
modelos = {NOMBRE_ELEGIDO: (paquete["modelo"], config["umbral"])}
for nombre, m in paquete["comparadores"].items():
    modelos[nombre] = (m, config["comparadores"][nombre]["umbral"])
prueba_hecha = F.REGISTRO_PRUEBA.exists()
tabla = cargar_tabla()           # None si no está el dataset (por ejemplo, en Hugging Face)
galeria = [n for n in GALERIA if tabla is not None and n in tabla.index]
fotos_prueba = sorted(tabla.index[tabla['conjunto'] == 'prueba']) if tabla is not None else []

# ---------------------------------------------------------------- barra superior
PAGINAS = {"inicio": ("Inicio", "inicio"), "segmentar": ("Segmentar imagen", "imagen"),
           "info": ("Información del modelo", "info")}
pagina = st.query_params.get("pagina", "inicio")
pagina = pagina if pagina in PAGINAS else "inicio"
enlaces = "".join(f'<a href="?pagina={k}" target="_self" class="{"activa" if k == pagina else ""}">'
                  f'{icono(ic, 20)} {texto}</a>' for k, (texto, ic) in PAGINAS.items())
st.markdown(f'<div class="barra"><div class="marca"><span class="logo">🦎</span> IguanaSeg</div>'
            f'<div class="nav">{enlaces}</div></div>', unsafe_allow_html=True)

fondo_portada = (f"linear-gradient(90deg, rgba(14,40,22,.92) 0%, rgba(14,40,22,.75) 45%, rgba(14,40,22,.1) 100%), "
                 f"url(data:image/jpeg;base64,{portada(tabla.loc[FOTO_PORTADA, 'foto'])})"
                 if tabla is not None and FOTO_PORTADA in tabla.index else
                 f"linear-gradient(90deg, {VERDE_OSCURO}, {VERDE})")
if pagina == "inicio":      # la portada solo va en el inicio
    st.markdown(f'<div class="portada" style="background-image: {fondo_portada};">'
                f'<h1>Segmentación de iguanas<br>camufladas</h1>'
                f'<p>Herramienta basada en aprendizaje automático para identificar y segmentar iguanas '
                f'en fotografías de su entorno.</p></div>', unsafe_allow_html=True)


def titulo_tarjeta(texto, ic):
    st.markdown(f'<div class="titulo-tarjeta">{icono(ic, 30, "#1b2a1f")} {texto}</div>', unsafe_allow_html=True)


# ================================================================ INICIO
def cuadricula(fotos, por_fila, estado):
    """Miniaturas clicables: al hacer clic se elige la foto (y se segmenta)."""
    for fila in range(0, len(fotos), por_fila):
        cols = st.columns(por_fila)
        for col, n in zip(cols, fotos[fila:fila + por_fila]):
            elegida = n == estado.elegida
            with col, st.container(key=f"mini_{n}"):
                st.markdown(f'<div class="marco"><img class="miniatura {"elegida" if elegida else ""}" '
                            f'src="data:image/jpeg;base64,{miniatura(tabla.loc[n, "foto"])}" title="Foto {n}">'
                            + ('<div class="check">✓</div>' if elegida else "") + "</div>",
                            unsafe_allow_html=True)
                if st.button(f"Foto {n}", key=f"g{n}", type="tertiary"):
                    estado.elegida = n
                    st.rerun()


def pagina_inicio():
    """Elegir una imagen ya la segmenta (no hay botón aparte): galería de ejemplos o subida."""
    estado = st.session_state
    estado.setdefault("elegida", galeria[0] if galeria else None)
    estado.setdefault("ronda", 0)            # cambia la clave del cargador para vaciarlo
    izquierda, derecha = st.columns([1, 1.3], gap="large")

    with izquierda, st.container(key="tarjeta_sel"):
        titulo_tarjeta("Selecciona una imagen", "imagen")
        opciones = ((["Galería de ejemplos"] if galeria else []) + (["Fotos de prueba"] if tabla is not None else [])
                    + ["Subir mi imagen"])
        modo = st.segmented_control("Origen", opciones, default=opciones[0], key="modo",
                                    label_visibility="collapsed", width="stretch") or opciones[0]
        contenido, nombre, externa, foto = None, "", False, None
        if modo == "Galería de ejemplos":
            cuadricula(galeria, 3, estado)
            if estado.elegida in galeria:
                foto = estado.elegida
            st.caption("Haz clic en una foto para segmentarla. Son fotos de desarrollo donde el modelo acierta. "
                       "La predicción no es del modelo final: la hizo, en la validación cruzada, un modelo que nunca "
                       "vio fotos de ese lugar. En las 129 fotos de desarrollo el IoU medio es 0.108.")
        elif modo == "Fotos de prueba":
            if not prueba_hecha:
                st.markdown('<div class="vacio">Las 19 fotos de prueba (lugares L11, L12, L15 y L16) se mantienen '
                            'ocultas hasta la prueba final. Se habilitan aquí cuando se ejecuta la fase C del '
                            'cuaderno 03_prueba_final.ipynb.</div>', unsafe_allow_html=True)
            else:
                cuadricula(fotos_prueba, 4, estado)
                if estado.elegida in fotos_prueba:
                    foto = estado.elegida
                st.caption("Fotos que ningún modelo vio al entrenar ni al elegir la configuración: se usan solo "
                           "en la prueba final. Se segmentan con el modelo final. Están todas, no solo los aciertos.")
        else:
            archivo = st.file_uploader("Imagen (jpg o png)", type=["jpg", "jpeg", "png"],
                                       label_visibility="collapsed", key=f"subida{estado.ronda}")
            if archivo is not None:
                contenido, nombre, externa = archivo.getvalue(), archivo.name, True
                st.image(abrir_subida(contenido), width="stretch")
            st.caption("El modelo se entrenó solo con fotos del dataset BIOS, donde la iguana es pequeña y está "
                       "lejos (cerca del 1 % de la foto). En fotos de otro tipo, por ejemplo con la iguana de cerca, "
                       "casi nunca la encuentra.")

        if foto is not None:
            contenido, nombre = leer_bytes(tabla.loc[foto, "foto"]), f"foto {foto}"

    with derecha, st.container(key="tarjeta_res"):
        titulo_tarjeta("Resultado de la segmentación", "barras")
        if contenido is None:
            st.markdown('<div class="vacio">Elige o sube una imagen y se segmentará automáticamente.</div>',
                        unsafe_allow_html=True)
            return
        modelo, umbral = modelos[NOMBRE_ELEGIDO]
        mapa = mapa_cv(foto) if foto is not None and tabla.loc[foto, "conjunto"] == "desarrollo" else None
        with st.spinner("Calculando las 45 entradas de cada píxel y segmentando..."):
            rgb, valido, _ = procesar(contenido, externa)
            if mapa is None:
                mapa = probabilidad(modelo, NOMBRE_ELEGIDO, contenido, externa)
                origen = ("Modelo final. Esta foto es de prueba: el modelo no la vio al entrenar."
                          if foto is not None and tabla.loc[foto, "conjunto"] == "prueba" else
                          "Modelo final. Ojo: esta foto es de desarrollo y el modelo la vio al entrenar."
                          if foto is not None else "Modelo final.")
            else:
                origen = ("Predicción de la validación cruzada: la hizo un modelo entrenado sin las fotos "
                          f"de este lugar ({tabla.loc[foto, 'escena']}), igual que en el cuaderno 02.")
        pred = F.segmentar(mapa, valido, umbral, config.get("limpieza"))
        zonas = zonas_candidatas(mapa, valido, config["limpieza"])
        verdad = (F.leer_mascara(tabla.loc[foto, "mascara"], tamano=(valido.shape[1], valido.shape[0]))
                  if foto is not None else None)          # máscara humana (solo fotos del dataset)
        columnas = st.columns(3 if verdad is not None else 2)
        columnas[0].image(dibujar_zonas(rgb, zonas), width="stretch")
        columnas[0].markdown('<div class="etiqueta"><span>Zonas candidatas</span></div>', unsafe_allow_html=True)
        columnas[1].image((pred * 255).astype(np.uint8), width="stretch")
        columnas[1].markdown('<div class="etiqueta"><span>Máscara del modelo</span></div>',
                             unsafe_allow_html=True)
        if verdad is not None:
            columnas[2].image(dibujar_contorno(rgb, verdad), width="stretch")
            columnas[2].markdown('<div class="etiqueta"><span>Máscara humana</span></div>',
                                 unsafe_allow_html=True)
        if len(zonas) > 1:
            st.caption(f"Zonas numeradas de la más grande a la más pequeña. La máscara del modelo es la zona 1"
                       f"{' y la humana (en rojo) es la respuesta correcta' if verdad is not None else ''}; si la iguana no "
                       f"está ahí, revisa las otras (en validación cruzada la iguana cayó en la zona 1 en el 29 % de "
                       f"las fotos y en alguna de las 3 zonas en el 38 %).")
        st.write("")
        pct = 100 * pred[valido].mean()
        e1, e2 = st.columns([1.6, 1], vertical_alignment="center")
        if pct >= 0.2:
            e1.markdown(f'<div class="estado"><div class="ok">✓</div><div><b>Segmentación completada</b><br>'
                        f'Se ha identificado la región correspondiente a la iguana ({pct:.1f} % de la imagen).'
                        f'</div></div>', unsafe_allow_html=True)
        else:     # una mancha de menos del 0.2 % no es una iguana: se avisa en vez de darla por buena
            e1.markdown(f'<div class="estado aviso"><div class="ok">!</div><div><b>No se encontró la iguana</b>'
                        f'<br>El modelo solo marcó una mancha muy pequeña ({pct:.2f} % de la imagen).'
                        + (' Es habitual en fotos distintas a las del dataset.' if externa else '')
                        + '</div></div>', unsafe_allow_html=True)
        if verdad is not None:        # hay máscara humana: se compara
            solapes = [F.iou(z[valido], verdad[valido]) for z in zonas]
            aciertan = [str(z) for z, v in enumerate(solapes, start=1) if v >= 0.1]    # zonas que cubren la iguana
            mejor = (f"la zona {aciertan[0]}" if len(aciertan) == 1 else
                     "las zonas " + ", ".join(aciertan[:-1]) + " y " + aciertan[-1]) if aciertan else None
            st.markdown(f'<div class="etiqueta" style="text-align:left;margin:.8rem 0 .2rem"><span>IoU '
                        f'{F.iou(pred[valido], verdad[valido]):.3f}</span> <span>Dice '
                        f'{F.dice(pred[valido], verdad[valido]):.3f}</span> <span>contra la máscara humana</span>'
                        + (f' <span>la iguana está en {mejor}</span>' if mejor else '') + '</div>',
                        unsafe_allow_html=True)
        st.caption(origen)
        tamano = tamano_original(contenido, externa)
        e2.download_button("⤓  Descargar máscara", mascara_png(pred, tamano), file_name="mascara_iguana.png",
                           mime="image/png", width="stretch", help=f"PNG de {tamano[0]}×{tamano[1]}, el tamaño de la foto")
        e2.download_button("⤓  Descargar puntajes", puntajes_png(mapa, tamano), file_name="puntajes_iguana.png",
                           mime="image/png", width="stretch", type="secondary",
                           help="Mapa de puntajes del modelo (más claro = más parecido a iguana); no es una probabilidad calibrada")
        if e2.button("↻  Procesar otra imagen", type="secondary", width="stretch"):
            estado.elegida = None
            estado.ronda += 1
            st.rerun()


# ================================================================ SEGMENTAR (análisis detallado)
def pagina_segmentar():
    izquierda, derecha = st.columns([1, 2.4], gap="large")
    with izquierda, st.container(key="tarjeta_ctrl"):
        titulo_tarjeta("Imagen y modelo", "imagen")
        origenes = (["Foto del dataset"] if tabla is not None else []) + ["Subir imagen"]
        origen = st.segmented_control("Origen", origenes, default=origenes[0], width="stretch") or origenes[0]
        contenido, verdad, titulo, externa = None, None, "", False
        if origen == "Foto del dataset":
            conjuntos = ["desarrollo"] + (["prueba"] if prueba_hecha else [])
            disponibles = tabla[tabla["conjunto"].isin(conjuntos)]
            n = st.selectbox("Foto", disponibles.index,
                             format_func=lambda k: f"{k} · {tabla.loc[k, 'escena']} · {tabla.loc[k, 'conjunto']}")
            contenido = leer_bytes(tabla.loc[n, "foto"])
            verdad = F.leer_mascara(tabla.loc[n, "mascara"])
            titulo = f"Foto {n} ({tabla.loc[n, 'escena']}, {tabla.loc[n, 'conjunto']})"
            if not prueba_hecha:
                st.caption("Las 19 fotos de prueba se habilitan después de la prueba final (cuaderno 03).")
            if tabla.loc[n, "conjunto"] == "desarrollo":
                st.caption("El modelo final se entrenó con las fotos de desarrollo: en ellas el resultado es optimista.")
        else:
            archivo = st.file_uploader("Imagen (jpg o png)", type=["jpg", "jpeg", "png"])
            if archivo is not None:
                contenido, titulo, externa = archivo.getvalue(), archivo.name, True
            archivo_gt = st.file_uploader("Máscara humana (opcional, blanco = iguana)", type=["png", "jpg"])
            if archivo_gt is not None:
                verdad = np.array(Image.open(archivo_gt).convert("L")) > 127

        nombre_modelo = st.selectbox("Modelo", list(modelos))
        modelo, umbral_cv = modelos[nombre_modelo]
        umbral = st.slider("Umbral de probabilidad", 0.0, 1.0, float(umbral_cv), 0.01,
                           help=f"El umbral elegido en la validación cruzada es {umbral_cv:.2f}")
        lim = config.get("limpieza") or {"umbral": umbral_cv, "area_min": "mayor"}
        usar_limpieza = st.checkbox("Limpiar la máscara", value=bool(config.get("limpieza")) and nombre_modelo == NOMBRE_ELEGIDO)
        areas = [str(a) for a in F.AREAS_LIMPIEZA]
        area_min = st.selectbox("Área mínima de mancha (px)", areas, index=areas.index(str(lim["area_min"])),
                                disabled=not usar_limpieza, help="'mayor' = solo la mancha más grande")

    with derecha, st.container(key="tarjeta_res"):
        titulo_tarjeta("Análisis detallado" + (f" · {titulo}" if titulo else ""), "barras")
        if contenido is None:
            st.markdown('<div class="vacio">Elige una foto del dataset o sube una imagen.</div>', unsafe_allow_html=True)
            return
        with st.spinner("Calculando entradas y probabilidades..."):
            rgb, valido, _ = procesar(contenido, externa)
            mapa = probabilidad(modelo, nombre_modelo, contenido, externa)
        if verdad is not None and verdad.shape != valido.shape:      # la máscara se lleva al tamaño de la foto
            verdad = np.array(Image.fromarray(verdad).resize((valido.shape[1], valido.shape[0]), Image.NEAREST))
        limpieza = ({"umbral": umbral, "area_min": area_min if area_min == "mayor" else int(area_min)}
                    if usar_limpieza else None)
        pred = F.segmentar(mapa, valido, umbral, limpieza)

        col1, col2, col3 = st.columns(3)
        col1.image(F.superponer(rgb, None, verdad), width="stretch",
                   caption="Foto" + (" (máscara humana en verde)" if verdad is not None else ""))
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
        tamano = tamano_original(contenido, externa)
        st.download_button(f"⤓  Descargar máscara (PNG {tamano[0]}×{tamano[1]})", mascara_png(pred, tamano),
                           file_name="mascara_iguana.png", mime="image/png")
        st.download_button(f"⤓  Descargar puntajes (PNG {tamano[0]}×{tamano[1]})", puntajes_png(mapa, tamano),
                           file_name="puntajes_iguana.png", mime="image/png")

        if origen == "Subir imagen":
            st.markdown("#### Datalake")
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
            elif st.button("Guardar foto y máscara en BIOS_subidas/", type="secondary"):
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


# ================================================================ INFORMACIÓN DEL MODELO
def pagina_info():
    cv = config["cv"]
    ref = None
    if F.CSV_EXPERIMENTOS.exists():
        t = pd.read_csv(F.CSV_EXPERIMENTOS).set_index("experimento")
        if "base_regresion_logistica" in t.index:
            ref = t.loc["base_regresion_logistica"]
    with st.container(key="tarjeta_info"):
        titulo_tarjeta("Información del modelo", "info")
        cifras = [(f"{cv['iou_media']:.3f}", f"IoU medio en validación (± {cv['iou_desv']:.3f})"),
                  (f"{cv['dice_media']:.3f}", f"Dice medio en validación (± {cv['dice_desv']:.3f})")]
        if ref is not None:
            cifras.append((f"{cv['iou_media'] / ref['iou_media']:.1f}×", "IoU frente a la regresión logística "
                           f"({ref['iou_media']:.3f})"))
        cifras.append((f"{config['resolucion'][0]}×{config['resolucion'][1]}", "resolución de trabajo (px)"))
        for col, (v, texto) in zip(st.columns(len(cifras)), cifras):
            col.markdown(f'<div class="cifra"><div class="v">{v}</div><div class="t">{texto}</div></div>',
                         unsafe_allow_html=True)
        st.write("")
        p = config["params"]
        st.markdown(f"""
**Cómo funciona.** El modelo clasifica cada píxel como *iguana* o *fondo*:
1. La foto se lleva a {config['resolucion'][0]}×{config['resolucion'][1]} px y se marcan como no válidas las franjas negras del borde.
2. Para cada píxel se calculan **45 entradas** de color (RGB, HSV, Lab) y textura (variación local, bordes, LBP, filtros de Gabor y promedios a varias escalas).
3. Un **{config['modelo']}** ({p.get('n_estimators')} árboles, tasa de aprendizaje {p.get('learning_rate')}) da la probabilidad de iguana de cada píxel.
4. **Limpieza:** se corta en {config['limpieza']['umbral']:.2f}, se suaviza la máscara y se conserva la mancha más grande.

**Cómo se evaluó.** Validación cruzada de 5 pliegues agrupada por lugar (cada lugar completo en un solo pliegue), con las 129 fotos de desarrollo del dataset BIOS. Las 19 fotos de prueba se usan una sola vez al final.

**Limitaciones** (análisis de errores en el cuaderno 02):
- Falla casi siempre con iguanas pequeñas (menos del 1 % de la foto) y en fotos a contraluz.
- En muchas fallas sí marca la iguana, pero la limpieza conserva otra mancha más grande.
- El resultado depende mucho del lugar: hay escenas de follaje donde la iguana es casi indistinguible por color y textura.
""")
        figuras = [(F.RUTA_RESULTADOS / "comparacion_modelos.png", "Comparación de los modelos base (validación cruzada, "
                    f"sin limpieza; el elegido suma ajuste de hiperparámetros y limpieza: IoU {cv['iou_media']:.3f})"),
                   (F.RUTA_RESULTADOS / "analisis_errores" / "iou_por_grupo.png", "Dónde acierta y dónde falla")]
        for ruta, texto in figuras:
            if ruta.exists():
                st.markdown(f"**{texto}**")
                st.image(str(ruta), width="stretch")
        if prueba_hecha:
            st.markdown("**Resultados de la prueba final**")
            st.dataframe(pd.read_csv(F.RUTA_PRUEBA / "resumen.csv", index_col=0).round(3))


{"inicio": pagina_inicio, "segmentar": pagina_segmentar, "info": pagina_info}[pagina]()
