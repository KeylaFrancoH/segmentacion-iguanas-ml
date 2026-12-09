"""Funciones comunes de los cuadernos 02 y 03 (y de la interfaz).

Todo lo que se usa en más de un lugar vive aquí, para que la selección de modelos (02),
la prueba final (03) y la interfaz calculen las entradas, las métricas y la limpieza
exactamente igual.
"""
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import local_binary_pattern
from skimage.filters import gabor_kernel
from skimage.morphology import disk
from skimage.segmentation import relabel_sequential, slic
from scipy import sparse

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# ---------------------------------------------------------------------------
# Rutas y ajustes generales
# ---------------------------------------------------------------------------
PROYECTO = Path(__file__).resolve().parent
RUTA_DATOS = PROYECTO / "BIOS_por_escenas"
BIOS = RUTA_DATOS / "BIOS_RGB"
RUTA_CARACT = PROYECTO / "caracteristicas"       # configurar() lo cambia a caracteristicas/<etiqueta>
RUTA_RESULTADOS = PROYECTO / "BIOS_resultados"
RUTA_SELECCION = RUTA_RESULTADOS / "seleccion"
RUTA_PRUEBA = RUTA_RESULTADOS / "prueba_final"
CSV_EXPERIMENTOS = RUTA_RESULTADOS / "resultados_experimentos.csv"
CONFIG_FINAL = RUTA_RESULTADOS / "config_final.json"
MODELO_FINAL = RUTA_RESULTADOS / "modelo_final.joblib"
REGISTRO_PRUEBA = RUTA_PRUEBA / "registro.json"

# Datalake: catálogo del dataset (zona curada) y fotos subidas en la interfaz
CATALOGO = RUTA_DATOS / "catalogo.csv"
RUTA_SUBIDAS = PROYECTO / "BIOS_subidas"
REGISTRO_SUBIDAS = RUTA_SUBIDAS / "registro_subidas.csv"
FUENTE_DATASET = "kaggle hvelesaca/iguanadataset v3"
DIST_CASI_IGUAL = 10            # bits distintos (de 256) para considerar dos fotos casi iguales

SEMILLA = 42
N_PLIEGUES = 5
# Los tamaños medidos en píxeles (filtros de las entradas, limpieza, contexto, margen de la
# iguana) se definieron a 512 px de ancho; a otra resolución se escalan con el ancho de la foto
# para cubrir la misma zona de la escena.
ANCHO_REF = 512
# Una foto subida más grande que el dataset se achica hasta 1440 px de lado mayor.
LADO_MAX = 1440

# Configuración de las entradas (ver configurar). La elegida es 512x384 sin aumento: las pruebas
# a resolución original y con aumento de datos no la superaron (BIOS_resultados/pruebas/).
RESOLUCION = (512, 384)         # "original" (1440x1080 o 640x480) o (ancho, alto)
ESCALAR_FILTROS = True          # escalar los filtros de las entradas con el ancho de la foto
# Aumento de datos: solo para las fotos de entrenamiento (nunca validación ni prueba).
# Cada foto de desarrollo tiene AUMENTOS variantes de luz y color: <foto>_a1, <foto>_a2.
AUMENTOS = 0


def configurar(resolucion=None, aumentos=None, escalar_filtros=None):
    """Cambia la resolución, el aumento o el escalado de filtros. Cada combinación guarda sus
    características en su propia carpeta caracteristicas/<etiqueta>/, así no se mezclan."""
    global RESOLUCION, AUMENTOS, ESCALAR_FILTROS, RUTA_CARACT, ANCHO, ALTO
    if resolucion is not None:
        RESOLUCION = resolucion if resolucion == "original" else tuple(resolucion)
    if aumentos is not None:
        AUMENTOS = int(aumentos)
    if escalar_filtros is not None:
        ESCALAR_FILTROS = bool(escalar_filtros)
    # ANCHO, ALTO: tamaño fijo de trabajo (None con resolución original, que varía por foto)
    ANCHO, ALTO = (None, None) if RESOLUCION == "original" else RESOLUCION
    RUTA_CARACT = PROYECTO / "caracteristicas" / etiqueta_config()
    return etiqueta_config()


def etiqueta_config():
    res = "original" if RESOLUCION == "original" else f"{RESOLUCION[0]}x{RESOLUCION[1]}"
    return f"{res}_aum{AUMENTOS}" + ("_filtros_escalados" if ESCALAR_FILTROS and RESOLUCION == "original" else "")


configurar()

# Muestreo de píxeles para entrenar
MAX_IGUANA_POR_FOTO = 3000
FONDO_POR_FOTO = 3000
MUESTRA_KNN = 10000             # k-NN es lento: se entrena con una muestra más pequeña



def escala(forma):
    """Cuántas veces más ancha es la foto que la referencia de 512 px."""
    return forma[1] / ANCHO_REF


def rejilla(forma):
    """k-NN es lento: en la validación cruzada se evalúa en una rejilla regular con unos
    256x192 puntos por foto (1 de cada 2 píxeles a 512 de ancho, 1 de cada 6 a 1440)."""
    paso = max(1, round(2 * escala(forma)))
    r = np.zeros(forma, bool)
    r[::paso, ::paso] = True
    return r

BORDES_PROB = np.linspace(0, 1, 101)    # umbrales 0 %, 1 %, ..., 100 %

# ---------------------------------------------------------------------------
# Lectura de la partición por escenas (sale del cuaderno 01)
# ---------------------------------------------------------------------------
def cargar_tabla():
    """Una fila por foto: rutas, carpeta, lugar (escena), fold y conjunto."""
    assert BIOS.is_dir(), f"No encontré {BIOS}. Ejecuta primero 01_analisis_y_particion.ipynb."
    part = pd.read_csv(RUTA_DATOS / "particion_escenas.csv", dtype={"numero": str})
    part["numero"] = part["numero"].str.zfill(3)
    part = part.set_index("numero")

    filas = {}
    for carpeta in ("train", "val", "test"):
        for ruta in sorted((BIOS / carpeta / "Imgs").glob("*.*")):      # .jpg y .png
            filas[ruta.stem] = {"foto": str(ruta),
                                "mascara": str(BIOS / carpeta / "GT" / f"{ruta.stem}.png"),
                                "carpeta": carpeta}
    tabla = pd.DataFrame.from_dict(filas, orient="index").sort_index()
    tabla.index.name = "foto"

    assert len(tabla) == 148, f"Hay {len(tabla)} fotos, se esperaban 148."
    assert all(Path(m).exists() for m in tabla["mascara"]), "Hay fotos sin máscara."
    assert set(tabla.index) == set(part.index), "particion_escenas.csv no coincide con las fotos."

    tabla["escena"] = part.loc[tabla.index, "lugar"]
    tabla["fold"] = part.loc[tabla.index, "fold"].astype(int)            # -1 = prueba
    tabla["particion_autor"] = part.loc[tabla.index, "particion_original"]
    assert (tabla["carpeta"] == part.loc[tabla.index, "particion_nueva"]).all()
    tabla["conjunto"] = np.where(tabla["fold"] == -1, "prueba", "desarrollo")
    return tabla


# ---------------------------------------------------------------------------
# Imágenes, máscaras y máscara de validez
# ---------------------------------------------------------------------------
def mascara_validez(img, negro_exacto=2, min_pixeles=500):
    """True = píxel válido. Quita las franjas negras del registro: píxeles con brillo <= 2
    que forman una zona pegada al borde de al menos 500 px (mismo criterio del cuaderno 01)."""
    g = np.array(img.convert("L"))
    etiquetas, _ = ndimage.label(g <= negro_exacto)
    tocan_borde = set(np.unique(np.concatenate([etiquetas[0], etiquetas[-1],
                                                etiquetas[:, 0], etiquetas[:, -1]]))) - {0}
    tamano_comp = np.bincount(etiquetas.ravel())
    invalidas = [k for k in tocan_borde if tamano_comp[k] >= min_pixeles]
    return ~np.isin(etiquetas, invalidas)


def preparar_imagen(img):
    """Imagen PIL -> (rgb alto x ancho x 3 uint8, válido alto x ancho bool).
    Con RESOLUCION = "original" la foto queda a su tamaño (solo si el lado mayor pasa de 1440 px,
    como en fotos subidas, se achica a 1440 sin deformarla). Con (ancho, alto) se lleva a ese tamaño;
    la validez se calcula a tamaño original y se achica por vecino más cercano."""
    img = img.convert("RGB")
    if RESOLUCION != "original":
        valido = Image.fromarray(mascara_validez(img)).resize(RESOLUCION, Image.NEAREST)
        return np.array(img.resize(RESOLUCION, Image.BOX)), np.array(valido)
    if max(img.size) > LADO_MAX:
        f = LADO_MAX / max(img.size)
        img = img.resize((round(img.width * f), round(img.height * f)), Image.BOX)
    return np.array(img), mascara_validez(img)


def leer_mascara(ruta, tamano=None):
    m = Image.open(ruta).convert("L")
    if tamano is not None:
        m = m.resize(tamano, Image.NEAREST)
    return np.array(m) > 127                 # True = iguana


# ---------------------------------------------------------------------------
# Las 45 entradas de cada píxel
# ---------------------------------------------------------------------------
NOMBRES = (["R", "G", "B", "H", "S", "V", "L", "a", "b",
            "media7", "variacion7", "variacion15", "bordes", "laplaciano"]
           + [f"{c}_s{s}" for s in (2, 6, 12) for c in ("L", "a", "b")]
           + ["variacion31"]
           + ["contraste_L", "contraste_a", "contraste_b"]
           + [f"lbp{k}" for k in range(10)]
           + [f"gabor_f{f}_{t}" for f in (0.1, 0.25) for t in (0, 45, 90, 135)])

_KERNELS_GABOR = {}


def kernels_gabor(e=1.0):
    """Kernels de Gabor (2 frecuencias x 4 direcciones); a escala e la frecuencia se divide por e."""
    e = round(e, 3)
    if e not in _KERNELS_GABOR:
        _KERNELS_GABOR[e] = [gabor_kernel(frequency=f / e, theta=np.deg2rad(t))
                             for f in (0.1, 0.25) for t in (0, 45, 90, 135)]
    return _KERNELS_GABOR[e]


def _impar(x):
    return max(1, 2 * round((x - 1) / 2) + 1)


def variacion_local(x, tam):
    media = ndimage.uniform_filter(x, tam)
    media2 = ndimage.uniform_filter(x * x, tam)
    return np.sqrt(np.maximum(media2 - media * media, 0))


def entradas(rgb):
    """rgb alto x ancho x 3 uint8 -> alto x ancho x 45 float16 (a la resolución que llegue).
    Los tamaños de los filtros están definidos a 512 px de ancho. Con ESCALAR_FILTROS se
    multiplican por e = ancho / 512 (a 1440 px, e = 2.8): cada entrada mira la misma zona de la
    escena que a 512, pero con el detalle de la resolución original. A 512 px, e = 1."""
    e = escala(rgb.shape) if ESCALAR_FILTROS else 1.0
    rgb01 = rgb.astype(np.float32) / 255
    hsv = rgb2hsv(rgb01)
    lab = rgb2lab(rgb01).astype(np.float32)
    L = lab[..., 0]
    # Bordes y Laplaciano: sobre L suavizado a la escala, y multiplicados por e y e² para que
    # su magnitud no dependa de la resolución
    Ls = ndimage.gaussian_filter(L, 0.5 * (e - 1)) if e > 1 else L
    capas = [rgb01[..., 0], rgb01[..., 1], rgb01[..., 2],
             hsv[..., 0], hsv[..., 1], hsv[..., 2],
             lab[..., 0], lab[..., 1], lab[..., 2],
             ndimage.uniform_filter(L, _impar(7 * e)),
             variacion_local(L, _impar(7 * e)),
             variacion_local(L, _impar(15 * e)),
             e * np.hypot(ndimage.sobel(Ls, 0), ndimage.sobel(Ls, 1)),
             e * e * ndimage.laplace(Ls)]
    for s in (2, 6, 12):                                  # color del entorno a 3 escalas
        for c in range(3):
            capas.append(ndimage.gaussian_filter(lab[..., c], s * e))
    capas.append(variacion_local(L, _impar(31 * e)))      # variación amplia
    for c in range(3):                                    # contraste local
        capas.append(lab[..., c] - ndimage.gaussian_filter(lab[..., c], 20 * e))
    lbp = local_binary_pattern((L * 2.55).astype(np.uint8), P=8, R=max(1.0, e), method="uniform")
    for k in range(10):                                   # frecuencia de cada micro-patrón
        capas.append(ndimage.uniform_filter((lbp == k).astype(np.float32), _impar(15 * e)))
    L01 = L / 100
    for kern in kernels_gabor(e):                         # magnitud de Gabor, suavizada
        real = fftconvolve(L01, np.real(kern), mode="same")
        imag = fftconvolve(L01, np.imag(kern), mode="same")
        capas.append(ndimage.gaussian_filter(np.hypot(real, imag), 4 * e))
    return np.stack(capas, axis=-1).astype(np.float16)


# ---------------------------------------------------------------------------
# Caché de características en disco (se calculan una sola vez)
# ---------------------------------------------------------------------------
def aumentar(rgb, k, semilla):
    """Variante k de una foto de entrenamiento (aumento de datos). Devuelve (rgb, voltear).
    k = 1: luz. Gamma 0.8-1.25, contraste ±20 %, brillo ±30 % y espejo horizontal.
    k = 2: color y sombra. Temperatura de color ±12 % (más cálida o más fría), una sombra en
           degradado que oscurece hasta 20-45 % un lado de la foto y brillo ±15 %.
    La máscara y la validez no cambian, salvo el espejo, que se aplica igual a las tres."""
    g = np.random.default_rng(semilla)
    x = rgb.astype(np.float32) / 255
    voltear = False
    if k == 1:
        x = x ** g.uniform(0.8, 1.25)
        media = x.mean()
        x = (x - media) * g.uniform(0.8, 1.2) + media
        x = x * g.uniform(0.7, 1.3)
        voltear = True
    else:
        t = g.uniform(-0.12, 0.12)
        x = x * np.array([1 + t, 1, 1 - t], np.float32)
        alto, ancho = x.shape[:2]
        ang = g.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:alto, 0:ancho].astype(np.float32)
        d = np.cos(ang) * xx / ancho + np.sin(ang) * yy / alto
        d = (d - d.min()) / (d.max() - d.min())
        x = x * (1 - g.uniform(0.2, 0.45) * d)[..., None] * g.uniform(0.85, 1.15)
    rgb_k = np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
    return (rgb_k[:, ::-1] if voltear else rgb_k), voltear


def _calcular_una(n, ruta_foto, ruta_mascara, aumentos, calcular, config):
    """Entradas de una foto (y de sus variantes aumentadas, si es de desarrollo).
    config: la configuración del proceso principal (los procesos de joblib empiezan con la de fábrica)."""
    configurar(**config)
    rgb, valido = preparar_imagen(Image.open(ruta_foto))
    # Las máscaras del dataset están todas a 1024x768 (la resolución en que se anotaron): se llevan
    # al tamaño de la foto por vecino más cercano, para que sigan siendo binarias
    mascara = leer_mascara(ruta_mascara, tamano=(rgb.shape[1], rgb.shape[0]))
    if calcular:
        np.save(RUTA_CARACT / f"{n}.npy", entradas(rgb))
    salida = [(n, valido, mascara)]
    for k in range(1, aumentos + 1):
        clave = f"{n}_a{k}"
        rgb_k, voltear = aumentar(rgb, k, SEMILLA * 1000 + int(n) * 10 + k)
        if calcular:
            np.save(RUTA_CARACT / f"{clave}.npy", entradas(rgb_k))
        v, m = (valido[:, ::-1].copy(), mascara[:, ::-1].copy()) if voltear else (valido, mascara)
        salida.append((clave, v, m))
    return salida


def calcular_caracteristicas(tabla, forzar=False, n_jobs=6):
    """Guarda caracteristicas/<foto>.npy (45 entradas, tamaño original), las variantes aumentadas
    <foto>_a1.npy y <foto>_a2.npy de las fotos de desarrollo, y caracteristicas/mascaras_validos.npz.
    Solo calcula las fotos que falten (o todas si forzar=True). n_jobs=6 porque cada foto de
    1440x1080 ocupa cerca de 1 GB de memoria mientras se calcula."""
    from joblib import Parallel, delayed
    RUTA_CARACT.mkdir(parents=True, exist_ok=True)
    config = {"resolucion": RESOLUCION, "aumentos": AUMENTOS, "escalar_filtros": ESCALAR_FILTROS}
    info = {"nombres": NOMBRES, "resolucion": RESOLUCION if RESOLUCION == "original" else list(RESOLUCION), "lado_max": LADO_MAX,
            "aumentos": AUMENTOS, "version_aumentos": 1, "escalar_filtros": ESCALAR_FILTROS}
    ruta_info = RUTA_CARACT / "info.json"
    if ruta_info.exists() and json.loads(ruta_info.read_text(encoding="utf-8")) != info:
        print("Las características guardadas usan otras entradas, resolución o aumentos: se recalculan.")
        forzar = True
    ruta_mv = RUTA_CARACT / "mascaras_validos.npz"
    aumentos = {n: AUMENTOS if tabla.loc[n, "conjunto"] == "desarrollo" else 0 for n in tabla.index}
    claves = {n: [n] + [f"{n}_a{k}" for k in range(1, aumentos[n] + 1)] for n in tabla.index}
    faltan = {n for n in tabla.index
              if forzar or not all((RUTA_CARACT / f"{c}.npy").exists() for c in claves[n])}
    if not faltan and ruta_mv.exists():
        print(f"Características ya calculadas ({len(tabla)} fotos) en {RUTA_CARACT}")
        return
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(_calcular_una)(n, tabla.loc[n, "foto"], tabla.loc[n, "mascara"],
                                                         aumentos[n], n in faltan, config)
                                  for n in tabla.index)
    mv = {}
    for salida in res:
        for clave, valido, mascara in salida:
            mv[f"v_{clave}"] = valido
            mv[f"m_{clave}"] = mascara
    np.savez_compressed(ruta_mv, **mv)
    ruta_info.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Características de {len(faltan)} fotos (y sus variantes) calculadas en {time.time() - t0:.0f} s")


@dataclass
class Datos:
    tabla: pd.DataFrame          # solo las fotos cargadas (originales)
    X: dict                      # foto o variante -> alto x ancho x 45 (float16, leído desde disco)
    mascaras: dict               # foto o variante -> alto x ancho bool (True = iguana)
    validos: dict                # foto o variante -> alto x ancho bool (True = píxel válido)
    variantes: dict              # foto -> [foto_a1, foto_a2] (vacía en las fotos de prueba)

    def con_variantes(self, fotos):
        """Las fotos de entrenamiento más sus variantes aumentadas."""
        return [c for n in fotos for c in [n] + self.variantes.get(n, [])]


def cargar_datos(conjuntos=("desarrollo",)):
    """Carga características, máscaras y validez de las fotos de los conjuntos pedidos.
    El cuaderno 02 solo carga 'desarrollo': las máscaras de prueba no se leen."""
    tabla = cargar_tabla()
    calcular_caracteristicas(tabla)
    tabla = tabla[tabla["conjunto"].isin(conjuntos)].copy()
    mv = np.load(RUTA_CARACT / "mascaras_validos.npz")
    variantes = {n: [f"{n}_a{k}" for k in range(1, AUMENTOS + 1)] if tabla.loc[n, "conjunto"] == "desarrollo"
                 else [] for n in tabla.index}
    claves = [c for n in tabla.index for c in [n] + variantes[n]]
    X = {c: np.load(RUTA_CARACT / f"{c}.npy", mmap_mode="r") for c in claves}
    mascaras = {c: mv[f"m_{c}"] for c in claves}
    validos = {c: mv[f"v_{c}"] for c in claves}
    return Datos(tabla, X, mascaras, validos, variantes)


def crear_pliegues(datos):
    """Los 5 folds del cuaderno 01 (columna fold): cada lugar completo en un solo fold."""
    dev = datos.tabla[datos.tabla["conjunto"] == "desarrollo"]
    pliegues = []
    for k in sorted(dev["fold"].unique()):
        val = list(dev.index[dev["fold"] == k])
        ent = list(dev.index[dev["fold"] != k])
        assert not set(dev.loc[ent, "escena"]) & set(dev.loc[val, "escena"])
        pliegues.append((ent, val))
    assert len(pliegues) == N_PLIEGUES
    return pliegues


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def iou(pred, verdad):
    union = np.logical_or(pred, verdad).sum()
    return float(np.logical_and(pred, verdad).sum() / union) if union > 0 else 1.0


def dice(pred, verdad):
    total = pred.sum() + verdad.sum()
    return float(2 * np.logical_and(pred, verdad).sum() / total) if total > 0 else 1.0


def conteos(puntaje, verdad, bordes):
    """Cuántos píxeles de iguana y de fondo caen en cada cajita de puntaje."""
    return np.histogram(puntaje[verdad], bordes)[0], np.histogram(puntaje[~verdad], bordes)[0]


def iou_dice_por_umbral(pos, neg, sentido="mayor"):
    """IoU y Dice para cada umbral (borde izquierdo de cada cajita).
    sentido='mayor': iguana si puntaje >= umbral; 'menor': iguana si puntaje < umbral."""
    if sentido == "mayor":
        vp = np.cumsum(pos[::-1])[::-1]
        fp = np.cumsum(neg[::-1])[::-1]
    else:
        vp = np.concatenate([[0], np.cumsum(pos)[:-1]])
        fp = np.concatenate([[0], np.cumsum(neg)[:-1]])
    fn = pos.sum() - vp
    return vp / np.maximum(vp + fp + fn, 1), 2 * vp / np.maximum(2 * vp + fp + fn, 1)


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def _hay_gpu():
    """True si XGBoost puede entrenar en una GPU NVIDIA (CUDA)."""
    try:
        import xgboost as xgb
        xgb.XGBClassifier(n_estimators=1, device="cuda").fit(np.zeros((4, 1)), [0, 1, 0, 1])
        return True
    except Exception:
        return False


# Gradient Boosting se entrena con XGBoost en la GPU (si hay una NVIDIA; sin GPU, en CPU con los
# mismos parámetros). Los demás modelos son de scikit-learn, que no usa GPU. Random Forest se
# probó en GPU con XGBoost y fue más lento (58 s) que scikit-learn con 16 núcleos (32 s).
DISPOSITIVO = "cuda" if _hay_gpu() else "cpu"
# Al predecir, XGBoost en GPU copia los datos desde la CPU; el aviso no indica un error
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")

PARAMS_BASE = {
    "Regresión logística": {"C": 1.0},
    "Árbol de decisión": {"max_depth": 12, "min_samples_leaf": 50},
    "Random Forest": {"n_estimators": 100, "max_depth": 15, "min_samples_leaf": 20},
    "Gradient Boosting": {"n_estimators": 200, "learning_rate": 0.1, "max_leaves": 31},
    "k-NN": {"n_neighbors": 15},
    "Naive Bayes": {"var_smoothing": 1e-9},
    # Gradient Boosting con las mejoras 1, 2 y 3 (ver SegmentadorMejorado)
    "GB mejorado": {"gb": {"n_estimators": 200, "learning_rate": 0.1, "max_leaves": 31},
                    "fondo_por_foto": 15000, "negativos_dificiles": 5000,
                    "relativas": True, "contexto": True},
    # Mezcla de Gradient Boosting por píxel y Gradient Boosting por superpíxel (ver SegmentadorSuperpixeles)
    "GB + superpíxeles": {"gb": {"n_estimators": 200, "learning_rate": 0.1, "max_leaves": 31},
                          "sp": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                                 "colsample_bytree": 0.6, "min_child_weight": 2, "reg_lambda": 5.0},
                          "n_segmentos": 800, "compacidad": 10, "frac_iguana": 0.5, "peso_superpixeles": 0.5},
}


def crear_modelo(nombre, params=None):
    p = dict(PARAMS_BASE[nombre] if params is None else params)
    if nombre == "Regresión logística":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **p))
    if nombre == "Árbol de decisión":
        return DecisionTreeClassifier(random_state=SEMILLA, **p)
    if nombre == "Random Forest":
        return RandomForestClassifier(n_jobs=-1, random_state=SEMILLA, **p)
    if nombre == "Gradient Boosting":
        from xgboost import XGBClassifier
        p.setdefault("max_depth", 0)              # árboles por número de hojas, como HistGradientBoosting
        return XGBClassifier(tree_method="hist", grow_policy="lossguide", device=DISPOSITIVO,
                             random_state=SEMILLA, **p)
    if nombre == "k-NN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=-1, **p))
    if nombre == "Naive Bayes":
        return GaussianNB(**p)
    raise ValueError(f"Modelo desconocido: {nombre}")


def muestra_entrenamiento(datos, lista_fotos, semilla):
    """Hasta 3000 píxeles de iguana y 3000 de fondo (válidos) por foto. Con aumento de datos
    ese cupo se reparte por igual entre la foto y sus 2 variantes (1000 + 1000 de cada una):
    el modelo ve más variedad de luz y color con la misma cantidad de filas."""
    g = np.random.default_rng(semilla)
    Xs, ys = [], []
    for n in datos.con_variantes(lista_fotos):
        partes = 1 + len(datos.variantes.get(n.split("_")[0], []))
        v, m = datos.validos[n], datos.mascaras[n]
        iguana = np.flatnonzero((m & v).ravel())
        fondo = np.flatnonzero((~m & v).ravel())
        iguana = g.choice(iguana, min(len(iguana), MAX_IGUANA_POR_FOTO // partes), replace=False)
        fondo = g.choice(fondo, min(len(fondo), FONDO_POR_FOTO // partes), replace=False)
        planos = np.asarray(datos.X[n]).reshape(-1, len(NOMBRES))
        Xs.append(planos[np.concatenate([iguana, fondo])])
        ys.append(np.concatenate([np.ones(len(iguana)), np.zeros(len(fondo))]))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys).astype(int)


def entrenar(nombre, params, datos, lista_fotos, semilla):
    if nombre == "GB mejorado":
        p = dict(PARAMS_BASE[nombre] if params is None else params)
        return SegmentadorMejorado(p).fit(datos, list(lista_fotos), semilla)
    if nombre == "GB + superpíxeles":
        p = dict(PARAMS_BASE[nombre] if params is None else params)
        return SegmentadorSuperpixeles(p).fit(datos, list(lista_fotos), semilla)
    modelo = crear_modelo(nombre, params)
    Xe, ye = muestra_entrenamiento(datos, lista_fotos, semilla)
    if nombre == "k-NN":
        idx = np.random.default_rng(semilla).choice(len(ye), min(len(ye), MUESTRA_KNN), replace=False)
        Xe, ye = Xe[idx], ye[idx]
    return modelo.fit(Xe, ye)


def para_cpu(modelo):
    """Deja un modelo XGBoost listo para predecir en CPU (para guardarlo y usarlo en la interfaz
    o en Hugging Face, donde no hay GPU). Los modelos de scikit-learn no cambian."""
    if isinstance(modelo, SegmentadorMejorado):
        for etapa in (modelo.etapa1, modelo.etapa2):
            if etapa is not None:
                para_cpu(etapa)
    elif isinstance(modelo, SegmentadorSuperpixeles):
        para_cpu(modelo.pixeles)
        para_cpu(modelo.sp)
    elif hasattr(modelo, "get_booster"):
        modelo.set_params(device="cpu")
    return modelo


def mapa_probabilidad(modelo, x, seleccion):
    """Mapa (alto x ancho) con la probabilidad de iguana en los píxeles seleccionados (0 fuera)."""
    if hasattr(modelo, "mapa"):                     # GB mejorado: necesita la foto completa
        return modelo.mapa(x, seleccion)
    mapa = np.zeros(seleccion.shape, np.float32)
    if seleccion.any():
        mapa[seleccion] = modelo.predict_proba(np.asarray(x)[seleccion].astype(np.float32))[:, 1]
    return mapa


# ---------------------------------------------------------------------------
# Gradient Boosting mejorado: mejoras 1 (muestreo), 2 (contexto) y 3 (entradas relativas)
# ---------------------------------------------------------------------------
NOMBRES_CONTEXTO = ["p", "p_suave2", "p_suave4", "p_suave8", "p_suave16",
                    "p_max9", "p_max25", "p_menos_entorno", "p_relativa_max", "p_percentil"]


def _contexto(p, sel):
    """Mejora 2. Entradas de contexto a partir del mapa de probabilidad de la etapa 1:
    la probabilidad del píxel, su promedio en el entorno a 4 escalas, el máximo cercano,
    cuánto sobresale de su entorno y su posición dentro de la foto (relativa al máximo y percentil)."""
    e = escala(p.shape)                        # los tamaños se definieron a 512 px de ancho
    w = sel.astype(np.float32)
    p = np.where(sel, p, 0).astype(np.float32)
    capas = [p]
    for s in (2, 4, 8, 16):                    # promedio ponderado que ignora los píxeles no válidos
        capas.append(ndimage.gaussian_filter(p, s * e) / np.maximum(ndimage.gaussian_filter(w, s * e), 1e-6))
    for t in (9, 25):
        capas.append(ndimage.maximum_filter(p, 2 * round(t * e / 2) + 1))
    capas.append(p - capas[4])
    valores = p[sel]
    capas.append(p / max(float(valores.max()), 1e-6) if valores.size else p)
    percentil = np.zeros_like(p)
    if valores.size:
        orden = np.argsort(np.argsort(valores))
        percentil[sel] = orden / max(len(valores) - 1, 1)
    capas.append(percentil)
    return np.stack(capas, axis=-1)


def _indices_muestra(mascara_v, g, n_iguana, n_fondo):
    """Índices (sobre los píxeles válidos) de hasta n_iguana de iguana y n_fondo de fondo, al azar."""
    iguana, fondo = np.flatnonzero(mascara_v), np.flatnonzero(~mascara_v)
    return np.concatenate([g.choice(iguana, min(len(iguana), n_iguana), replace=False),
                           g.choice(fondo, min(len(fondo), n_fondo), replace=False)])


def _indices_dificiles(mascara, valido, p, n):
    """Mejora 1b. Los n píxeles de fondo que el modelo más confunde con iguana (mayor probabilidad),
    sin contar un margen alrededor de la iguana (3 px a 512 de ancho), donde la máscara humana es imprecisa."""
    mascara_v = mascara[valido]
    lejos = ~ndimage.binary_dilation(mascara, iterations=max(1, round(3 * escala(mascara.shape))))[valido]
    candidatos = np.flatnonzero(~mascara_v & lejos)
    return candidatos[np.argsort(p[valido][candidatos])[::-1][:n]]


class SegmentadorMejorado:
    """Gradient Boosting (XGBoost, GPU si hay) con tres mejoras contra los falsos positivos.

    1. Muestreo: el fondo se muestrea en proporción más realista (3000 iguana : 15000 fondo por foto)
       y se agregan "negativos difíciles": los 5000 píxeles de fondo por foto que un primer modelo
       confunde con iguana (medidos fuera de muestra, con una validación interna por lugares).
    2. Contexto (auto-context, apilamiento en dos etapas): la etapa 1 da un mapa de probabilidad;
       la etapa 2 recibe las entradas del píxel más 10 entradas de ese mapa en el entorno
       (promedios a varias escalas, máximo cercano, percentil en la foto). Así aprende que la iguana
       es una mancha compacta y que un píxel suelto parecido a iguana entre hojas no lo es.
       Para entrenar la etapa 2 se usan mapas fuera de muestra (si no, la etapa 1 sería demasiado
       confiada en sus propias fotos de entrenamiento).
    3. Entradas relativas a la foto: a las 45 entradas se suman las mismas 45 estandarizadas con la
       media y la desviación de su propia foto (corrige diferencias de luz entre fotos).
    """

    def __init__(self, params):
        self.params = params
        self.etapa1 = None
        self.etapa2 = None

    def _gb(self):
        return crear_modelo("Gradient Boosting", self.params["gb"])

    def _filas(self, x, valido, p_contexto=None):
        """Matriz (píxeles válidos x entradas) de una foto."""
        filas = np.asarray(x)[valido].astype(np.float32)
        if self.params["relativas"]:
            media, desv = filas.mean(axis=0), filas.std(axis=0) + 1e-6
            filas = np.hstack([filas, (filas - media) / desv])
        if p_contexto is not None:
            filas = np.hstack([filas, _contexto(p_contexto, valido)[valido]])
        return filas

    def _mapa_etapa(self, modelo, x, valido, p_contexto=None):
        mapa = np.zeros(valido.shape, np.float32)
        if valido.any():
            mapa[valido] = modelo.predict_proba(self._filas(x, valido, p_contexto))[:, 1]
        return mapa

    def _entrenar_en(self, datos, fotos, indices, contextos=None):
        Xs, ys = [], []
        for n in fotos:
            v = datos.validos[n]
            filas = self._filas(datos.X[n], v, None if contextos is None else contextos[n])
            Xs.append(filas[indices[n]])
            ys.append(datos.mascaras[n][v][indices[n]])
        return self._gb().fit(np.vstack(Xs), np.concatenate(ys).astype(int))

    def fit(self, datos, fotos, semilla):
        """fotos: las originales de entrenamiento. Sus variantes aumentadas (datos.variantes) se
        suman a las muestras al azar, repartiendo el cupo de cada foto entre ella y sus variantes."""
        from sklearn.model_selection import GroupKFold
        P = self.params
        g = np.random.default_rng(semilla)

        def muestra(c, partes):
            return _indices_muestra(datos.mascaras[c][datos.validos[c]], g,
                                    MAX_IGUANA_POR_FOTO // partes, P["fondo_por_foto"] // partes)

        base, completa = {}, {}
        for n in fotos:
            claves = [n] + datos.variantes.get(n, [])
            for c in claves:
                base[c] = muestra(c, len(claves))          # cupo repartido entre foto y variantes
            completa[n] = muestra(n, 1)                     # cupo entero (etapa 2 con contexto)

        # Mapas fuera de muestra de las fotos de entrenamiento (validación interna por lugares;
        # una foto y sus variantes siempre quedan del mismo lado). Solo de las fotos originales.
        lugares = datos.tabla.loc[fotos, "escena"].to_numpy()
        fuera = {}
        for ent, val in GroupKFold(n_splits=3).split(fotos, groups=lugares):
            m = self._entrenar_en(datos, datos.con_variantes([fotos[i] for i in ent]), base)
            for i in val:
                n = fotos[i]
                fuera[n] = self._mapa_etapa(m, datos.X[n], datos.validos[n])

        # Mejora 1b: negativos difíciles según los mapas fuera de muestra
        dificiles = {n: _indices_dificiles(datos.mascaras[n], datos.validos[n], fuera[n],
                                           P["negativos_dificiles"]) for n in fotos}

        if P["contexto"]:
            # Etapa 1 (da el mapa de contexto) con fotos y variantes. La etapa 2 necesita el mapa
            # fuera de muestra de cada foto, que solo existe para las originales.
            self.etapa1 = self._entrenar_en(datos, datos.con_variantes(fotos), base)
            indices = {n: np.unique(np.concatenate([completa[n], dificiles[n]])) for n in fotos}
            self.etapa2 = self._entrenar_en(datos, fotos, indices, contextos=fuera)
        else:
            indices = dict(base)
            for n in fotos:
                indices[n] = np.unique(np.concatenate([base[n], dificiles[n]]))
            self.etapa2 = self._entrenar_en(datos, datos.con_variantes(fotos), indices)
        return self

    def mapa(self, x, seleccion):
        contexto = self._mapa_etapa(self.etapa1, x, seleccion) if self.etapa1 is not None else None
        return self._mapa_etapa(self.etapa2, x, seleccion, contexto)


# ---------------------------------------------------------------------------
# Superpíxeles (fase A5 del cuaderno 02)
# ---------------------------------------------------------------------------
def superpixeles(x, seleccion, n_segmentos=800, compacidad=10):
    """Divide la foto en superpíxeles con SLIC: k-means sobre color (Lab) y posición, sin entrenamiento.
    Usa las entradas R, G, B (0-1) de x. Devuelve etiquetas 1..k (0 = píxel no válido)."""
    rgb = np.clip(np.asarray(x[..., :3], dtype=np.float32), 0, 1)
    seg = slic(rgb, n_segments=n_segmentos, compactness=compacidad, start_label=1, channel_axis=-1)
    seg[~seleccion] = 0           # (el argumento mask= de slic falla en scikit-image 0.26)
    return relabel_sequential(seg)[0]


def caracteristicas_superpixeles(x, seg):
    """Una fila por superpíxel: media y desviación de las 45 entradas, su diferencia con la media de los
    superpíxeles vecinos (contraste con el entorno), log del área y número de vecinos (137 columnas)."""
    k = int(seg.max())
    d = len(NOMBRES)
    if k == 0:
        return np.zeros((0, 3 * d + 2), np.float32), np.zeros(0)
    et = seg.ravel()
    dentro = et > 0
    et_d = et[dentro] - 1
    X = np.asarray(x, dtype=np.float32).reshape(-1, d)[dentro]
    area = np.bincount(et_d, minlength=k).astype(np.float64)
    a = np.maximum(area, 1)[:, None]
    media = np.stack([np.bincount(et_d, X[:, c], minlength=k) for c in range(d)], 1) / a
    media2 = np.stack([np.bincount(et_d, X[:, c] ** 2, minlength=k) for c in range(d)], 1) / a
    desv = np.sqrt(np.maximum(media2 - media ** 2, 0))
    # Vecinos: superpíxeles distintos que se tocan en horizontal o vertical
    pares = np.concatenate([np.stack([seg[:, :-1].ravel(), seg[:, 1:].ravel()], 1),
                            np.stack([seg[:-1, :].ravel(), seg[1:, :].ravel()], 1)])
    pares = pares[(pares[:, 0] != pares[:, 1]) & (pares[:, 0] > 0) & (pares[:, 1] > 0)] - 1
    A = sparse.coo_matrix((np.ones(len(pares)), (pares[:, 0], pares[:, 1])), shape=(k, k)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    n_vecinos = np.asarray(A.sum(1)).ravel()
    media_vecinos = (A @ media) / np.maximum(n_vecinos, 1)[:, None]
    caract = np.hstack([media, desv, media - media_vecinos, np.log1p(area)[:, None], n_vecinos[:, None]])
    return caract.astype(np.float32), area


class SegmentadorSuperpixeles:
    """Promedio de dos Gradient Boosting: uno por píxel (el de siempre, con las 45 entradas) y otro por
    superpíxel (SLIC), que decide para cada grupo de píxeles de color parecido con las características
    del grupo y de sus vecinos. El de superpíxeles aporta contexto y bordes que siguen el color; el de
    píxeles, el detalle fino. Todo es aprendizaje clásico: k-means (SLIC) + Gradient Boosting."""

    def __init__(self, params):
        self.params = params
        self.pixeles = None
        self.sp = None

    def _superpixeles(self, x, seleccion):
        return superpixeles(x, seleccion, self.params["n_segmentos"], self.params["compacidad"])

    def fit(self, datos, fotos, semilla):
        from xgboost import XGBClassifier
        p = self.params
        Xe, ye = muestra_entrenamiento(datos, fotos, semilla)
        self.pixeles = crear_modelo("Gradient Boosting", p["gb"]).fit(Xe, ye)
        Xs, ys = [], []
        for n in datos.con_variantes(fotos):
            x, v = np.asarray(datos.X[n]), datos.validos[n]
            seg = self._superpixeles(x, v)
            caract, area = caracteristicas_superpixeles(x, seg)
            et = seg.ravel()
            dentro = et > 0
            iguana = np.bincount(et[dentro] - 1, datos.mascaras[n].ravel()[dentro], minlength=len(area))
            Xs.append(caract)
            ys.append(iguana / np.maximum(area, 1) >= p["frac_iguana"])     # superpíxel mayormente iguana
        X, y = np.vstack(Xs), np.concatenate(ys).astype(int)
        positivos = max(int(y.sum()), 1)
        self.sp = XGBClassifier(tree_method="hist", device=DISPOSITIVO, random_state=semilla,
                                scale_pos_weight=(len(y) - positivos) / positivos, **p["sp"])
        self.sp.fit(X, y)
        return self

    def mapa_superpixeles(self, x, seleccion):
        """Probabilidad del modelo de superpíxeles, pintada en los píxeles de cada superpíxel."""
        seg = self._superpixeles(x, seleccion)
        caract, _ = caracteristicas_superpixeles(x, seg)
        prob = self.sp.predict_proba(caract)[:, 1] if len(caract) else np.zeros(0)
        return np.concatenate([[0.0], prob]).astype(np.float32)[seg]

    def mapa(self, x, seleccion):
        x = np.asarray(x)
        w = self.params["peso_superpixeles"]
        mapa = (1 - w) * mapa_probabilidad(self.pixeles, x, seleccion) + w * self.mapa_superpixeles(x, seleccion)
        return np.where(seleccion, mapa, 0).astype(np.float32)


# ---------------------------------------------------------------------------
# Limpieza de la máscara (post-procesamiento)
# ---------------------------------------------------------------------------
EST = disk(2)
AREAS_LIMPIEZA = [0, 50, 200, 500, 1000, "mayor"]      # "mayor" = solo la mancha más grande
UMBRALES_LIMPIEZA = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _morfologia(pred):
    """Apertura y cierre (disco de radio 2 px a 512 de ancho) y relleno de huecos."""
    e = escala(pred.shape)
    est = disk(max(1, round(2 * e))) if e != 1 else EST
    pred = ndimage.binary_opening(pred, est)
    pred = ndimage.binary_closing(pred, est)
    return ndimage.binary_fill_holes(pred)


def _filtrar_manchas(pred, etiquetas, tamanos, area_min):
    """Quita las manchas pequeñas. area_min está en píxeles a 512 de ancho: se escala a la foto."""
    if len(tamanos) == 0 or area_min == 0:
        return pred
    if area_min == "mayor":
        return etiquetas == (1 + tamanos.argmax())
    e = escala(pred.shape)
    return np.isin(etiquetas, 1 + np.flatnonzero(tamanos >= area_min * e * e))


def limpiar(pred, valido, area_min):
    pred = _morfologia(pred)
    etiquetas, k = ndimage.label(pred)
    tamanos = ndimage.sum(pred, etiquetas, range(1, k + 1)) if k > 0 else np.array([])
    return _filtrar_manchas(pred, etiquetas, tamanos, area_min) & valido


def segmentar(mapa, valido, umbral, limpieza=None):
    """Mapa de probabilidad -> máscara binaria (con limpieza si se pide)."""
    if limpieza:
        return limpiar(mapa >= limpieza["umbral"], valido, limpieza["area_min"])
    return (mapa >= umbral) & valido


# ---------------------------------------------------------------------------
# Registro de experimentos
# ---------------------------------------------------------------------------
def _json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def guardar_json(ruta, datos):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=_json), encoding="utf-8")


def leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def guardar_entorno():
    """BIOS_resultados/entorno.txt: versión de Python y pip freeze."""
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    texto = (f"# Fecha: {datetime.now():%Y-%m-%d %H:%M}\n# Python {sys.version}\n"
             f"# {platform.platform()}\n# Ejecutable: {sys.executable}\n\n{freeze}")
    (RUTA_RESULTADOS / "entorno.txt").write_text(texto, encoding="utf-8")
    print(f"Versiones guardadas en {RUTA_RESULTADOS / 'entorno.txt'}")


def registrar_experimento(fila):
    """Agrega (o reemplaza, si ya existe con ese nombre) una fila en resultados_experimentos.csv."""
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    nueva = pd.DataFrame([fila])
    if CSV_EXPERIMENTOS.exists():
        viejo = pd.read_csv(CSV_EXPERIMENTOS)
        viejo = viejo[viejo["experimento"] != fila["experimento"]]
        nueva = pd.concat([viejo, nueva], ignore_index=True)
    # Si el CSV está abierto en Excel, Windows no deja escribirlo: se reintenta durante 5 minutos
    for intento in range(60):
        try:
            nueva.to_csv(CSV_EXPERIMENTOS, index=False)
            return
        except PermissionError:
            if intento == 0:
                print(f"{CSV_EXPERIMENTOS.name} está abierto en otro programa (¿Excel?): ciérralo para continuar.")
            time.sleep(5)
    raise PermissionError(f"No se pudo escribir {CSV_EXPERIMENTOS}: ciérralo en Excel y vuelve a ejecutar.")


def tabla_experimentos():
    return pd.read_csv(CSV_EXPERIMENTOS) if CSV_EXPERIMENTOS.exists() else pd.DataFrame()


def _fila(nombre_exp, modelo, params, umbral, ious, dices, t_ent, t_pred, descripcion, limpieza=None):
    fila = {"experimento": nombre_exp, "fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "semilla": SEMILLA,
            "modelo": modelo, "params": json.dumps(params, ensure_ascii=False, default=_json),
            "umbral": umbral,
            "limpieza": json.dumps(limpieza, ensure_ascii=False) if limpieza else "",
            "iou_media": float(np.mean(ious)), "iou_desv": float(np.std(ious)),
            "dice_media": float(np.mean(dices)), "dice_desv": float(np.std(dices))}
    fila.update({f"iou_pliegue_{k}": float(v) for k, v in enumerate(ious)})
    fila.update({f"dice_pliegue_{k}": float(v) for k, v in enumerate(dices)})
    fila.update({"entrenar_s": t_ent, "predecir_s": t_pred, "descripcion": descripcion})
    return fila


def _ya_existe(nombre_exp):
    t = tabla_experimentos()
    return (not t.empty and nombre_exp in set(t["experimento"])
            and (RUTA_SELECCION / nombre_exp / "config.json").exists())


def _curvas(carpeta, titulo, x, ious_pliegue, dices_pliegue, elegido, etiqueta_x):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
    for eje, curvas, nombre in [(ejes[0], ious_pliegue, "IoU"), (ejes[1], dices_pliegue, "Dice")]:
        for k, c in enumerate(curvas):
            eje.plot(x, c, lw=1, alpha=0.5, label=f"pliegue {k}")
        eje.plot(x, np.mean(curvas, axis=0), lw=2.5, color="black", label="media")
        eje.axvline(elegido, color="red", ls="--", label=f"elegido = {elegido:.2f}")
        eje.set_xlabel(etiqueta_x); eje.set_ylabel(f"{nombre} medio por foto"); eje.grid(alpha=0.3)
    ejes[0].legend(fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(carpeta / "curvas.png", dpi=110)
    plt.close(fig)


def ejecutar_experimento(nombre_exp, modelo, params, datos, pliegues, descripcion="", repetir=False):
    """Validación cruzada agrupada de un modelo con unos hiperparámetros.

    Guarda en BIOS_resultados/seleccion/<nombre_exp>/: config.json, metricas_por_imagen.csv,
    curvas.png y mapas_val.npz (probabilidades de validación, para elegir la limpieza),
    y agrega una fila a resultados_experimentos.csv. Si el experimento ya existe se lee
    de disco en vez de repetirlo (a menos que repetir=True)."""
    carpeta = RUTA_SELECCION / nombre_exp
    if not repetir and _ya_existe(nombre_exp):
        print(f"[{nombre_exp}] ya ejecutado: se lee de {carpeta}")
        return leer_json(carpeta / "config.json")

    carpeta.mkdir(parents=True, exist_ok=True)
    params = dict(PARAMS_BASE[modelo] if params is None else params)
    knn = modelo == "k-NN"
    conteos_pliegue, mapas = [], {}
    t_ent = t_pred = 0.0
    for i, (ent, val) in enumerate(pliegues):
        t0 = time.time()
        m = entrenar(modelo, params, datos, ent, SEMILLA + i)
        t_ent += time.time() - t0
        t0 = time.time()
        cont = {}
        for n in val:
            sel = datos.validos[n] & rejilla(datos.validos[n].shape) if knn else datos.validos[n]
            mapa = mapa_probabilidad(m, datos.X[n], sel)
            cont[n] = conteos(mapa[sel], datos.mascaras[n][sel], BORDES_PROB)
            if not knn:
                mapas[n] = np.round(mapa * 255).astype(np.uint8)
        t_pred += time.time() - t0
        conteos_pliegue.append(cont)
        print(f"[{nombre_exp}] pliegue {i}: listo ({time.time() - t0:.0f} s prediciendo)")

    # Umbral: el que da el mejor IoU medio, promediando las 5 rondas
    curvas = {n: iou_dice_por_umbral(*c) for cont in conteos_pliegue for n, c in cont.items()}
    iou_p = np.array([np.mean([curvas[n][0] for n in cont], axis=0) for cont in conteos_pliegue])
    dice_p = np.array([np.mean([curvas[n][1] for n in cont], axis=0) for cont in conteos_pliegue])
    k = int(iou_p.mean(axis=0).argmax())
    umbral = float(BORDES_PROB[k])

    por_imagen = pd.DataFrame([{"foto": n, "lugar": datos.tabla.loc[n, "escena"],
                                "fold": int(datos.tabla.loc[n, "fold"]),
                                "iou": curvas[n][0][k], "dice": curvas[n][1][k]}
                               for cont in conteos_pliegue for n in cont])
    por_imagen.to_csv(carpeta / "metricas_por_imagen.csv", index=False)
    if mapas:
        np.savez_compressed(carpeta / "mapas_val.npz", **mapas)
    _curvas(carpeta, f"{nombre_exp} ({modelo})", BORDES_PROB[:-1], iou_p, dice_p, umbral, "umbral de probabilidad")

    fila = _fila(nombre_exp, modelo, params, umbral, iou_p[:, k], dice_p[:, k],
                 t_ent / len(pliegues), t_pred / len(pliegues), descripcion)
    registrar_experimento(fila)
    config = {"experimento": nombre_exp, "tipo": "modelo", "modelo": modelo, "params": params,
              "umbral": umbral, "semilla": SEMILLA, "descripcion": descripcion,
              "muestreo": {"max_iguana_por_foto": MAX_IGUANA_POR_FOTO, "fondo_por_foto": FONDO_POR_FOTO,
                           "muestra_knn": MUESTRA_KNN if knn else None},
              "evaluacion": "rejilla de unos 256x192 puntos por foto" if knn else "todos los píxeles válidos",
              "resolucion": RESOLUCION, "aumentos": AUMENTOS, "filtros_escalados": ESCALAR_FILTROS, "entradas": NOMBRES,
              "pliegues": {int(datos.tabla.loc[v[0], "fold"]): v for _, v in pliegues},
              "iou_media": fila["iou_media"], "iou_desv": fila["iou_desv"],
              "dice_media": fila["dice_media"], "dice_desv": fila["dice_desv"],
              "iou_pliegues": list(iou_p[:, k]), "dice_pliegues": list(dice_p[:, k])}
    guardar_json(carpeta / "config.json", config)
    print(f"[{nombre_exp}] IoU {fila['iou_media']:.3f} ± {fila['iou_desv']:.3f} | "
          f"Dice {fila['dice_media']:.3f} ± {fila['dice_desv']:.3f} | umbral {umbral:.2f}")
    return config


# ---------------------------------------------------------------------------
# Referencias: regla de color y "marcar todo"
# ---------------------------------------------------------------------------
RANGOS_COLOR = {"R": (0, 1), "G": (0, 1), "B": (0, 1), "H": (0, 1), "S": (0, 1), "V": (0, 1),
                "L": (0, 100), "a": (-128, 128), "b": (-128, 128)}
N_CAJAS_COLOR = 64


def aplicar_regla(x, valido, regla):
    valor = np.asarray(x[..., NOMBRES.index(regla["canal"])], dtype=np.float32)
    pred = valor >= regla["umbral"] if regla["sentido"] == "mayor" else valor < regla["umbral"]
    return pred & valido


def ejecutar_regla_color(datos, pliegues, nombre_exp="regla_color", repetir=False):
    """'Si un solo canal de color pasa cierto valor, es iguana': 9 canales x 2 sentidos x 64 valores."""
    carpeta = RUTA_SELECCION / nombre_exp
    if not repetir and _ya_existe(nombre_exp):
        print(f"[{nombre_exp}] ya ejecutado: se lee de {carpeta}")
        return leer_json(carpeta / "config.json")
    carpeta.mkdir(parents=True, exist_ok=True)
    fotos_dev = [n for _, val in pliegues for n in val]
    cont = {}
    for n in fotos_dev:
        v = datos.validos[n]
        for j, canal in enumerate(NOMBRES[:9]):
            bordes = np.linspace(*RANGOS_COLOR[canal], N_CAJAS_COLOR + 1)
            cont[(n, canal)] = conteos(np.asarray(datos.X[n][..., j], np.float32)[v], datos.mascaras[n][v], bordes)

    mejor = None
    for canal in NOMBRES[:9]:
        for sentido in ("mayor", "menor"):
            curvas = {n: iou_dice_por_umbral(*cont[(n, canal)], sentido) for n in fotos_dev}
            iou_p = np.array([np.mean([curvas[n][0] for n in val], axis=0) for _, val in pliegues])
            k = int(iou_p.mean(axis=0).argmax())
            if mejor is None or iou_p.mean(axis=0)[k] > mejor["valor"]:
                dice_p = np.array([np.mean([curvas[n][1] for n in val], axis=0) for _, val in pliegues])
                mejor = {"canal": canal, "sentido": sentido, "k": k, "valor": iou_p.mean(axis=0)[k],
                         "iou_p": iou_p, "dice_p": dice_p, "curvas": curvas}
    bordes = np.linspace(*RANGOS_COLOR[mejor["canal"]], N_CAJAS_COLOR + 1)
    k = mejor["k"]
    regla = {"canal": mejor["canal"], "sentido": mejor["sentido"], "umbral": float(bordes[k])}

    por_imagen = pd.DataFrame([{"foto": n, "lugar": datos.tabla.loc[n, "escena"],
                                "fold": int(datos.tabla.loc[n, "fold"]),
                                "iou": mejor["curvas"][n][0][k], "dice": mejor["curvas"][n][1][k]}
                               for n in fotos_dev])
    por_imagen.to_csv(carpeta / "metricas_por_imagen.csv", index=False)
    _curvas(carpeta, f"Regla de color: iguana si {regla['canal']} "
                     f"{'>=' if regla['sentido'] == 'mayor' else '<'} umbral",
            bordes[:-1], mejor["iou_p"], mejor["dice_p"], regla["umbral"], f"valor de {regla['canal']}")
    fila = _fila(nombre_exp, "Regla de color", regla, regla["umbral"],
                 mejor["iou_p"][:, k], mejor["dice_p"][:, k], 0.0, 0.0, "referencia sin ML")
    registrar_experimento(fila)
    config = {"experimento": nombre_exp, "tipo": "regla_color", "regla": regla,
              "iou_media": fila["iou_media"], "iou_desv": fila["iou_desv"],
              "dice_media": fila["dice_media"], "dice_desv": fila["dice_desv"],
              "iou_pliegues": list(mejor["iou_p"][:, k]), "dice_pliegues": list(mejor["dice_p"][:, k])}
    guardar_json(carpeta / "config.json", config)
    signo = ">=" if regla["sentido"] == "mayor" else "<"
    print(f"Regla elegida: iguana si {regla['canal']} {signo} {regla['umbral']:.3f} "
          f"(IoU {fila['iou_media']:.3f} ± {fila['iou_desv']:.3f})")
    return config


def ejecutar_marcar_todo(datos, pliegues, nombre_exp="marcar_todo"):
    """Piso trivial: toda la foto es iguana. Un modelo que no lo supera no aprendió nada."""
    ious, dices = [], []
    for _, val in pliegues:
        ious.append(np.mean([datos.mascaras[n][datos.validos[n]].mean() for n in val]))
        dices.append(np.mean([dice(datos.validos[n], datos.mascaras[n] & datos.validos[n]) for n in val]))
    registrar_experimento(_fila(nombre_exp, "Marcar todo", {}, np.nan, ious, dices, 0.0, 0.0, "referencia trivial"))
    print(f"Marcar todo: IoU {np.mean(ious):.3f} ± {np.std(ious):.3f}")
    return {"iou_media": float(np.mean(ious)), "iou_desv": float(np.std(ious))}


# ---------------------------------------------------------------------------
# Búsqueda de la limpieza sobre los mapas de validación de un experimento
# ---------------------------------------------------------------------------
def buscar_limpieza(nombre_exp, datos, pliegues, repetir=False):
    nombre_l = f"{nombre_exp}+limpieza"
    carpeta = RUTA_SELECCION / nombre_l
    if not repetir and _ya_existe(nombre_l):
        print(f"[{nombre_l}] ya ejecutado: se lee de {carpeta}")
        return leer_json(carpeta / "config.json")
    base = leer_json(RUTA_SELECCION / nombre_exp / "config.json")
    ruta_mapas = RUTA_SELECCION / nombre_exp / "mapas_val.npz"
    if not ruta_mapas.exists():
        print(f"{nombre_exp} no tiene mapas completos (k-NN se evalúa en rejilla): no se busca limpieza.")
        return None
    carpeta.mkdir(parents=True, exist_ok=True)
    mapas = np.load(ruta_mapas)
    mapas = {n: mapas[n].astype(np.float32) / 255 for n in mapas.files}

    filas, detalle = [], {}
    t0 = time.time()
    for u in UMBRALES_LIMPIEZA:
        # La morfología depende solo del umbral: se hace una vez por foto y se prueban las áreas
        metr = {a: {} for a in AREAS_LIMPIEZA}
        for _, val in pliegues:
            for n in val:
                v, m = datos.validos[n], datos.mascaras[n][datos.validos[n]]
                pred = _morfologia(mapas[n] >= u)
                etiquetas, k = ndimage.label(pred)
                tamanos = ndimage.sum(pred, etiquetas, range(1, k + 1)) if k > 0 else np.array([])
                for a in AREAS_LIMPIEZA:
                    p = _filtrar_manchas(pred, etiquetas, tamanos, a)[v]
                    metr[a][n] = (iou(p, m), dice(p, m))
        for a in AREAS_LIMPIEZA:
            ious = [np.mean([metr[a][n][0] for n in val]) for _, val in pliegues]
            dices = [np.mean([metr[a][n][1] for n in val]) for _, val in pliegues]
            filas.append({"umbral": float(u), "area_min": str(a), "iou_media": np.mean(ious),
                          "iou_desv": np.std(ious), "dice_media": np.mean(dices)})
            detalle[(float(u), str(a))] = (ious, dices, metr[a])
    tabla = pd.DataFrame(filas).sort_values("iou_media", ascending=False)
    tabla.to_csv(carpeta / "busqueda_limpieza.csv", index=False)
    mejor = tabla.iloc[0]
    area = "mayor" if mejor["area_min"] == "mayor" else int(mejor["area_min"])
    limpieza = {"umbral": float(mejor["umbral"]), "area_min": area}
    ious, dices, metr = detalle[(float(mejor["umbral"]), str(mejor["area_min"]))]

    pd.DataFrame([{"foto": n, "lugar": datos.tabla.loc[n, "escena"], "fold": int(datos.tabla.loc[n, "fold"]),
                   "iou": metr[n][0], "dice": metr[n][1]} for _, val in pliegues for n in val]
                 ).to_csv(carpeta / "metricas_por_imagen.csv", index=False)

    piv = tabla.pivot(index="umbral", columns="area_min", values="iou_media")[[str(a) for a in AREAS_LIMPIEZA]]
    fig, eje = plt.subplots(figsize=(7, 5))
    im = eje.imshow(piv.values, aspect="auto", cmap="viridis")
    eje.set_xticks(range(len(piv.columns)), piv.columns); eje.set_yticks(range(len(piv.index)), piv.index)
    eje.set_xlabel("área mínima (px a 512 de ancho)"); eje.set_ylabel("umbral"); fig.colorbar(im, label="IoU medio")
    eje.set_title(f"Limpieza de {nombre_exp}")
    fig.tight_layout(); fig.savefig(carpeta / "curvas.png", dpi=110); plt.close(fig)

    fila = _fila(nombre_l, base["modelo"], base["params"], limpieza["umbral"], ious, dices,
                 0.0, (time.time() - t0) / len(pliegues), f"limpieza sobre {nombre_exp}", limpieza)
    registrar_experimento(fila)
    config = dict(base, experimento=nombre_l, tipo="modelo+limpieza", limpieza=limpieza,
                  experimento_base=nombre_exp, iou_media=fila["iou_media"], iou_desv=fila["iou_desv"],
                  dice_media=fila["dice_media"], dice_desv=fila["dice_desv"],
                  iou_pliegues=list(ious), dice_pliegues=list(dices))
    guardar_json(carpeta / "config.json", config)
    print(f"[{nombre_l}] IoU {fila['iou_media']:.3f} ± {fila['iou_desv']:.3f} "
          f"(umbral {limpieza['umbral']}, area_min {limpieza['area_min']}) | "
          f"sin limpieza: {base['iou_media']:.3f} ± {base['iou_desv']:.3f}")
    return config


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def superponer(rgb, pred=None, verdad=None, alpha=0.5):
    """Foto con la predicción en rojo y la máscara humana en contorno verde."""
    salida = rgb.astype(np.float32).copy()
    if pred is not None:
        salida[pred] = (1 - alpha) * salida[pred] + alpha * np.array([255, 0, 0])
    if verdad is not None:
        borde = verdad & ~ndimage.binary_erosion(verdad, iterations=2)
        salida[borde] = [0, 255, 0]
    return salida.astype(np.uint8)


# ---------------------------------------------------------------------------
# Datalake: huellas, catálogo y fotos subidas
# ---------------------------------------------------------------------------
# Zonas:
#   crudo     -> caché de kagglehub (dataset v3, no se modifica)
#   curado    -> BIOS_por_escenas/ (imágenes por partición + particion_escenas.csv + catalogo.csv)
#   derivado  -> caracteristicas/ y BIOS_resultados/
#   subidas   -> BIOS_subidas/ (fotos nuevas de la interfaz, su máscara y registro_subidas.csv)
def md5(contenido: bytes) -> str:
    """Huella exacta del archivo: dos archivos con el mismo md5 son la misma foto byte a byte."""
    return hashlib.md5(contenido).hexdigest()


def huella_visual(img, lado=16) -> str:
    """Huella de 256 bits (hex): la foto en gris a 16x16, cada bit = píxel más claro que la media.
    Fotos casi iguales (recomprimidas, redimensionadas) difieren en pocos bits."""
    g = np.asarray(img.convert("L").resize((lado, lado), Image.BOX), dtype=float)
    bits = (g > g.mean()).ravel()
    return np.packbits(bits).tobytes().hex()


def distancia_huellas(a: str, b: str) -> int:
    """Número de bits distintos entre dos huellas visuales (0 = idénticas)."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def cargar_catalogo():
    """Catálogo del dataset (cuaderno 01): una fila por foto con lugar, partición y huellas.
    None si no existe."""
    if not CATALOGO.exists():
        return None
    return pd.read_csv(CATALOGO, dtype={"numero": str, "md5": str, "huella": str})


def buscar_en_catalogo(contenido: bytes, catalogo):
    """¿La foto ya está en el dataset? Devuelve la foto más parecida del catálogo con
    tipo 'exacta' (mismo md5), 'casi igual' (<= DIST_CASI_IGUAL bits) o 'nueva'."""
    huella = huella_visual(Image.open(io.BytesIO(contenido)))
    resultado = {"md5": md5(contenido), "huella": huella, "tipo": "nueva"}
    if catalogo is None or catalogo.empty:
        return resultado
    distancias = catalogo["huella"].map(lambda h: distancia_huellas(h, huella))
    k = distancias.idxmin()
    fila = catalogo.loc[k]
    resultado.update(foto_parecida=fila["numero"], lugar=fila["lugar"], particion=fila["particion"],
                     distancia=int(distancias[k]))
    if (catalogo["md5"] == resultado["md5"]).any():
        fila = catalogo[catalogo["md5"] == resultado["md5"]].iloc[0]
        resultado.update(tipo="exacta", foto_parecida=fila["numero"], lugar=fila["lugar"],
                         particion=fila["particion"], distancia=0)
    elif resultado["distancia"] <= DIST_CASI_IGUAL:
        resultado["tipo"] = "casi igual"
    return resultado


def cargar_subidas():
    if not REGISTRO_SUBIDAS.exists():
        return pd.DataFrame()
    return pd.read_csv(REGISTRO_SUBIDAS, dtype={"md5": str, "foto_parecida": str})


def guardar_subida(contenido: bytes, nombre_archivo: str, pred, busqueda: dict, ajustes: dict):
    """Guarda una foto subida en BIOS_subidas/ con su máscara predicha y una fila en el registro.
    La foto se identifica por su md5: si se vuelve a subir, no se duplica, se actualiza su fila.
    Las subidas no entran al entrenamiento ni a la prueba; para usarlas hay que anotar la
    máscara a mano y asignarles un lugar (ver README, sección Datalake)."""
    clave = busqueda["md5"]
    formato = (Image.open(io.BytesIO(contenido)).format or "png").lower()
    extension = {"jpeg": "jpg"}.get(formato, formato)
    (RUTA_SUBIDAS / "Imgs").mkdir(parents=True, exist_ok=True)
    (RUTA_SUBIDAS / "Pred").mkdir(parents=True, exist_ok=True)
    (RUTA_SUBIDAS / "Imgs" / f"{clave}.{extension}").write_bytes(contenido)
    Image.fromarray((pred * 255).astype(np.uint8)).save(RUTA_SUBIDAS / "Pred" / f"{clave}.png")

    fila = {"md5": clave, "fecha": datetime.now().isoformat(timespec="seconds"),
            "archivo_original": nombre_archivo, "imagen": f"Imgs/{clave}.{extension}",
            "mascara_predicha": f"Pred/{clave}.png", "huella": busqueda["huella"],
            "coincidencia": busqueda["tipo"], "foto_parecida": busqueda.get("foto_parecida", ""),
            "distancia": busqueda.get("distancia", ""),
            # lugar: si es una foto del dataset se hereda; si no, queda por asignar
            "lugar": busqueda.get("lugar", "") if busqueda["tipo"] != "nueva" else "por asignar",
            "pct_iguana": round(100 * float(pred.mean()), 3), **ajustes}
    registro = cargar_subidas()
    if not registro.empty:
        registro = registro[registro["md5"] != clave]
    registro = pd.concat([registro, pd.DataFrame([fila])], ignore_index=True)
    registro.to_csv(REGISTRO_SUBIDAS, index=False)
    return fila
