"""Funciones compartidas por todos los cuadernos del proyecto de segmentación de iguanas.

Flujo:
    01  organiza las fotos por lugar (escena) y fija la partición (5 pliegues + prueba)
    02  convierte cada foto en una tabla: una fila por píxel con las características de PyRadiomics
    03-09  un cuaderno por modelo: misma tabla, mismos pliegues, misma métrica (AUC)
    10  compara los modelos y elige uno
    11  prueba única en las 19 fotos de prueba
    12  fotos nuevas de internet

Todo lo que necesita ser igual para todos los modelos (lectura de datos, pliegues, muestreo de
píxeles para entrenar, métricas y forma de guardar resultados) está aquí, así cada cuaderno de
modelo solo define su modelo.
"""
import json
import logging
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
PROYECTO = Path(__file__).resolve().parent
RUTA_DATOS = PROYECTO / "BIOS_por_escenas"
BIOS = RUTA_DATOS / "BIOS_RGB"
PARTICION = RUTA_DATOS / "particion_escenas.csv"
RUTA_CARACT = PROYECTO / "caracteristicas"            # tablas de PyRadiomics (no se suben a git)
RUTA_RESULTADOS = PROYECTO / "BIOS_resultados"
RUTA_MODELOS = RUTA_RESULTADOS / "modelos"            # una carpeta por modelo (cuadernos 03-09)
CSV_RESULTADOS = RUTA_RESULTADOS / "resultados_modelos.csv"
RUTA_IMAGENES_NUEVAS = PROYECTO / "imagenes_nuevas"

SEMILLA = 42
N_PLIEGUES = 5

# ---------------------------------------------------------------------------
# Tamaño de trabajo
# ---------------------------------------------------------------------------
# Todas las fotos (1440x1080 y 640x480, ambas 4:3) se llevan a 512x384.
RESOLUCION = (512, 384)          # (ancho, alto)
# Las características se calculan en TODOS los píxeles válidos (PASO = 1). Con PASO = 2 se
# calcularían en 1 de cada 4 (rejilla), unas 4 veces más rápido.
PASO = 1

# ---------------------------------------------------------------------------
# PyRadiomics
# ---------------------------------------------------------------------------
# Modo por píxel (voxel-based): para cada píxel se toma una ventana de
# (2*radio+1) x (2*radio+1) píxeles a su alrededor y se calculan las características de esa
# ventana. Se hace por separado en los canales R, G y B.
CANALES = ("R", "G", "B")
PARAMS_RADIOMICS = {
    "kernelRadius": 2,           # ventana 5x5
    "binWidth": 16,              # niveles de gris agrupados de 16 en 16 (0-255 -> 16 niveles) para las texturas
    "force2D": True,             # las fotos son 2D
    "maskedKernel": False,       # la ventana usa todos los píxeles vecinos, también los no válidos del borde
    "voxelBatch": 5000,          # píxeles por lote (controla la memoria)
}
# Las de forma (shape) no se usan: describen una región completa, y un píxel no tiene forma.
CLASES_RADIOMICS = ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm")


# ---------------------------------------------------------------------------
# Lectura de la partición por lugares (sale del cuaderno 01)
# ---------------------------------------------------------------------------
def cargar_tabla():
    """Una fila por foto: rutas de foto y máscara, lugar (escena), pliegue y conjunto.
    pliegue = -1 significa prueba."""
    assert BIOS.is_dir(), f"No encontré {BIOS}. Ejecuta primero 01_analisis_y_particion.ipynb."
    part = pd.read_csv(PARTICION, dtype={"numero": str})
    part["numero"] = part["numero"].str.zfill(3)
    part = part.set_index("numero")

    filas = {}
    for carpeta in ("train", "val", "test"):
        for ruta in sorted((BIOS / carpeta / "Imgs").glob("*.*")):      # .jpg y .png
            filas[ruta.stem] = {"foto": str(ruta),
                                "mascara": str(BIOS / carpeta / "GT" / f"{ruta.stem}.png"),
                                "carpeta": carpeta}
    tabla = pd.DataFrame.from_dict(filas, orient="index").sort_index()
    tabla.index.name = "numero"

    assert len(tabla) == 148, f"Hay {len(tabla)} fotos, se esperaban 148."
    assert all(Path(m).exists() for m in tabla["mascara"]), "Hay fotos sin máscara."
    assert set(tabla.index) == set(part.index), "particion_escenas.csv no coincide con las fotos."
    assert (tabla["carpeta"] == part.loc[tabla.index, "particion_nueva"]).all()

    tabla["lugar"] = part.loc[tabla.index, "lugar"]
    tabla["pliegue"] = part.loc[tabla.index, "fold"].astype(int)
    tabla["conjunto"] = np.where(tabla["pliegue"] == -1, "prueba", "desarrollo")
    assert (tabla["conjunto"] == "desarrollo").sum() == 129
    assert (tabla["conjunto"] == "prueba").sum() == 19
    return tabla


# ---------------------------------------------------------------------------
# Imágenes, máscaras y validez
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
    """Imagen PIL -> (rgb 384x512x3 uint8, válido 384x512 bool).
    La validez se calcula a tamaño original y se achica por vecino más cercano."""
    img = img.convert("RGB")
    valido = Image.fromarray(mascara_validez(img)).resize(RESOLUCION, Image.NEAREST)
    return np.array(img.resize(RESOLUCION, Image.BOX)), np.array(valido)


def leer_mascara(ruta):
    """Máscara de referencia a 512x384, True = iguana."""
    m = Image.open(ruta).convert("L").resize(RESOLUCION, Image.NEAREST)
    return np.array(m) > 127


def rejilla(forma):
    """True en los puntos de la rejilla (1 de cada PASO filas y columnas)."""
    r = np.zeros(forma, bool)
    r[::PASO, ::PASO] = True
    return r


# ---------------------------------------------------------------------------
# PyRadiomics: de foto a tabla
# ---------------------------------------------------------------------------
def _extractor():
    from radiomics import featureextractor
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    ext = featureextractor.RadiomicsFeatureExtractor(**PARAMS_RADIOMICS, verbose=False)
    ext.disableAllFeatures()
    for clase in CLASES_RADIOMICS:
        ext.enableFeatureClassByName(clase)
    return ext


def caracteristicas_imagen(rgb, valido):
    """Características de los píxeles válidos (de la rejilla si PASO > 1).

    Devuelve (X, nombres): X tiene forma (alto/PASO, ancho/PASO, n_caracteristicas) en float32;
    los puntos no válidos quedan en NaN. Las 3 primeras columnas son el valor del píxel en R, G y B;
    las demás son las de PyRadiomics de cada canal."""
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)   # el paralelismo es por foto

    puntos = rejilla(valido.shape) & valido
    filas, cols = np.nonzero(puntos)
    ext = _extractor()

    columnas, nombres = [], []
    for i, c in enumerate(CANALES):
        columnas.append(rgb[filas, cols, i].astype(np.float32))
        nombres.append(f"{c}_pixel")
    mascara = sitk.GetImageFromArray(puntos.astype(np.uint8)[None])
    for i, c in enumerate(CANALES):
        imagen = sitk.GetImageFromArray(rgb[:, :, i].astype(np.float32)[None])
        r = ext.execute(imagen, mascara, voxelBased=True)
        for nombre in sorted(k for k, v in r.items() if isinstance(v, sitk.Image)):
            mapa = sitk.GetArrayFromImage(r[nombre])[0]
            # El mapa viene recortado al rectángulo de la máscara; su origen dice dónde empieza.
            ox, oy = (int(round(v)) for v in r[nombre].GetOrigin()[:2])
            columnas.append(mapa[filas - oy, cols - ox].astype(np.float32))
            nombres.append(f"{c}_{nombre.replace('original_', '')}")

    alto, ancho = valido.shape
    X = np.full((alto // PASO, ancho // PASO, len(nombres)), np.nan, np.float32)
    X[filas // PASO, cols // PASO] = np.stack(columnas, axis=1)
    return X, nombres


def _calcular_una(numero, ruta_foto, ruta_mascara):
    t = time.time()
    rgb, valido = preparar_imagen(Image.open(ruta_foto))
    X, nombres = caracteristicas_imagen(rgb, valido)
    m = leer_mascara(ruta_mascara)
    np.save(RUTA_CARACT / f"{numero}.npy", X)
    np.savez_compressed(RUTA_CARACT / f"{numero}_mascaras.npz",
                        mascara=m[::PASO, ::PASO], valido=valido[::PASO, ::PASO])
    return numero, nombres, time.time() - t


def calcular_caracteristicas(tabla, n_jobs=-1, forzar=False):
    """Calcula y guarda en caracteristicas/ la tabla de cada foto de `tabla` que falte.
    Solo se debe llamar con fotos de desarrollo hasta la prueba final."""
    from joblib import Parallel, delayed
    RUTA_CARACT.mkdir(exist_ok=True)
    faltan = [n for n in tabla.index
              if forzar or not (RUTA_CARACT / f"{n}.npy").exists()
              or not (RUTA_CARACT / f"{n}_mascaras.npz").exists()]
    if not faltan:
        return pd.DataFrame(columns=["numero", "segundos"])
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_calcular_una)(n, tabla.loc[n, "foto"], tabla.loc[n, "mascara"]) for n in faltan)
    nombres = res[0][1]
    assert all(r[1] == nombres for r in res), "Las fotos dieron columnas distintas."
    ruta_nombres = RUTA_CARACT / "nombres.json"
    if ruta_nombres.exists():
        assert leer_json(ruta_nombres)["nombres"] == nombres, "Cambió la lista de características."
    guardar_json(ruta_nombres, {"nombres": nombres, "params_radiomics": PARAMS_RADIOMICS,
                                "clases": list(CLASES_RADIOMICS), "resolucion": RESOLUCION,
                                "paso": PASO})
    return pd.DataFrame([(r[0], r[2]) for r in res], columns=["numero", "segundos"])


def rellenar_4_3(img):
    """Lleva la imagen a proporción 4:3 agregando franjas negras (sin deformarla). Las fotos BIOS ya
    son 4:3 y no cambian. Las franjas negras tocan el borde, así que mascara_validez las descarta."""
    img = img.convert("RGB")
    ancho, alto = img.size
    nuevo_ancho, nuevo_alto = max(ancho, round(alto * 4 / 3)), max(alto, round(ancho * 3 / 4))
    if (nuevo_ancho, nuevo_alto) == (ancho, alto):
        return img
    lienzo = Image.new("RGB", (nuevo_ancho, nuevo_alto), (0, 0, 0))
    lienzo.paste(img, ((nuevo_ancho - ancho) // 2, (nuevo_alto - alto) // 2))
    return lienzo


def caracteristicas_archivo(ruta, destino):
    """Imagen nueva (sin máscara): la lleva a 4:3 con franjas negras, calcula sus características con
    la misma configuración y las guarda en `destino` (.npz con X, rgb y valido). Si ya existe, no la recalcula."""
    destino = Path(destino)
    if destino.exists():
        return destino, 0.0
    t = time.time()
    rgb, valido = preparar_imagen(rellenar_4_3(Image.open(ruta)))
    X, nombres = caracteristicas_imagen(rgb, valido)
    assert nombres == nombres_caracteristicas(), "Las columnas no coinciden con las del entrenamiento."
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino, X=X, rgb=rgb, valido=valido)
    return destino, time.time() - t


def predecir_mapa(modelo, X, valido, sigma=0):
    """Mapa de puntaje (alto x ancho) de una foto a partir de su tabla de características.
    NaN fuera de los píxeles válidos. Con sigma > 0 se suaviza (ver suavizar_mapa)."""
    Xv = np.nan_to_num(X[valido].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mapa = np.full(valido.shape, np.nan, np.float32)
    mapa[valido] = puntaje(modelo, Xv)
    return suavizar_mapa(mapa, valido, sigma)


# Valores de sigma (en píxeles de la foto de 512 x 384) que prueba el cuaderno 10; 0 = sin suavizar.
SIGMAS = [0, 2, 4, 8, 12]


def suavizar_mapa(mapa, valido, sigma):
    """Promedio gaussiano del puntaje de cada píxel con el de sus vecinos (radio ~ sigma).
    Solo se promedian píxeles válidos: las franjas negras no entran en el promedio.
    El modelo clasifica cada píxel por separado; el suavizado refuerza las zonas donde
    muchos vecinos tienen puntaje alto y apaga los píxeles sueltos. No cambia el modelo."""
    if not sigma:
        return mapa
    from scipy.ndimage import gaussian_filter
    num = gaussian_filter(np.where(valido, np.nan_to_num(mapa), 0.0).astype(np.float64), sigma)
    den = gaussian_filter(valido.astype(np.float64), sigma)
    out = np.full(valido.shape, np.nan, np.float32)
    out[valido] = num[valido] / np.maximum(den[valido], 1e-6)
    return out


def nombres_caracteristicas():
    return leer_json(RUTA_CARACT / "nombres.json")["nombres"]


def tabla_foto(numero):
    """La foto como tabla: una fila por píxel válido, con su posición en la foto
    a 512x384 (fila, columna), la etiqueta de la máscara (1 = iguana) y las 282 características."""
    X = np.load(RUTA_CARACT / f"{numero}.npy")
    mv = np.load(RUTA_CARACT / f"{numero}_mascaras.npz")
    v = mv["valido"]
    gi, gj = np.nonzero(v)
    tabla = pd.DataFrame(X[v], columns=nombres_caracteristicas())
    tabla.insert(0, "numero", numero)
    tabla.insert(1, "fila", gi * PASO)
    tabla.insert(2, "columna", gj * PASO)
    tabla.insert(3, "iguana", mv["mascara"][v].astype(int))
    return tabla


# ---------------------------------------------------------------------------
# Datos y pliegues
# ---------------------------------------------------------------------------
@dataclass
class Datos:
    tabla: pd.DataFrame          # fotos cargadas
    X: dict                      # numero -> (384, 512, n) float32 (leído de disco bajo demanda)
    mascaras: dict               # numero -> (384, 512) bool, True = iguana
    validos: dict                # numero -> (384, 512) bool, True = píxel válido
    nombres: list


def cargar_datos(conjuntos=("desarrollo",)):
    """Carga las tablas ya calculadas. Por defecto solo las 129 fotos de desarrollo:
    las de prueba no se leen hasta el cuaderno 11."""
    tabla = cargar_tabla()
    tabla = tabla[tabla["conjunto"].isin(conjuntos)].copy()
    faltan = [n for n in tabla.index if not (RUTA_CARACT / f"{n}.npy").exists()]
    assert not faltan, f"Faltan características de {len(faltan)} fotos. Ejecuta el cuaderno 02."
    X, mascaras, validos = {}, {}, {}
    for n in tabla.index:
        X[n] = np.load(RUTA_CARACT / f"{n}.npy", mmap_mode="r")
        mv = np.load(RUTA_CARACT / f"{n}_mascaras.npz")
        mascaras[n], validos[n] = mv["mascara"], mv["valido"]
    return Datos(tabla, X, mascaras, validos, nombres_caracteristicas())


def crear_pliegues(datos):
    """Los 5 pliegues del cuaderno 01: cada lugar completo cae en un solo pliegue."""
    dev = datos.tabla[datos.tabla["conjunto"] == "desarrollo"]
    pliegues = []
    for k in sorted(dev["pliegue"].unique()):
        val = list(dev.index[dev["pliegue"] == k])
        ent = list(dev.index[dev["pliegue"] != k])
        assert not set(dev.loc[ent, "lugar"]) & set(dev.loc[val, "lugar"])
        pliegues.append((ent, val))
    assert len(pliegues) == N_PLIEGUES
    return pliegues


# Muestreo de píxeles para entrenar: igual para todos los modelos
IGUANA_POR_FOTO = 3000
FONDO_POR_FOTO = 3000


def muestra_entrenamiento(datos, fotos, semilla=SEMILLA, iguana_por_foto=IGUANA_POR_FOTO,
                          fondo_por_foto=FONDO_POR_FOTO):
    """Hasta 3000 puntos de iguana y 3000 de fondo (válidos) por foto. Así la iguana, que ocupa
    poco de cada foto, queda equilibrada con el fondo y cada foto pesa lo mismo."""
    g = np.random.default_rng(semilla)
    Xs, ys = [], []
    for n in fotos:
        v, m = datos.validos[n], datos.mascaras[n]
        iguana = np.flatnonzero((m & v).ravel())
        fondo = np.flatnonzero((~m & v).ravel())
        iguana = g.choice(iguana, min(len(iguana), iguana_por_foto), replace=False)
        fondo = g.choice(fondo, min(len(fondo), fondo_por_foto), replace=False)
        planos = np.asarray(datos.X[n]).reshape(-1, len(datos.nombres))
        Xs.append(planos[np.concatenate([iguana, fondo])])
        ys.append(np.concatenate([np.ones(len(iguana)), np.zeros(len(fondo))]))
    X = np.vstack(Xs).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), np.concatenate(ys).astype(int)


def puntos_validos(datos, numero):
    """(X, y) de todos los puntos válidos de una foto, para evaluar."""
    v = datos.validos[numero]
    X = np.asarray(datos.X[numero])[v].astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), datos.mascaras[numero][v].astype(int)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def auc_roc(y, puntaje):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, puntaje)) if 0 < y.sum() < len(y) else np.nan


def pr_auc(y, puntaje):
    """Área bajo la curva precisión-sensibilidad (precisión promedio)."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, puntaje)) if y.sum() > 0 else np.nan


def iou(pred, verdad):
    union = np.logical_or(pred, verdad).sum()
    return float(np.logical_and(pred, verdad).sum() / union) if union > 0 else 1.0


def metricas_clasificacion(pred, verdad):
    """Sensibilidad, precisión y F1 de la clase iguana (pred y verdad: arreglos booleanos)."""
    tp = int(np.logical_and(pred, verdad).sum())
    n_pred, n_pos = int(pred.sum()), int(verdad.sum())
    sens = tp / n_pos if n_pos else 0.0
    prec = tp / n_pred if n_pred else 0.0
    f1 = 2 * tp / (n_pred + n_pos) if (n_pred + n_pos) else 0.0
    return {"sensibilidad": sens, "precision": prec, "f1": f1,
            "vp": tp, "fp": n_pred - tp, "fn": n_pos - tp, "vn": int(len(verdad) - n_pred - n_pos + tp)}


# Porcentajes de píxeles por foto que prueba el cuaderno 10 para la regla relativa.
PORCENTAJES = [0.5, 1, 2, 3, 4, 6]


def marcar_porcentaje(mapa, valido, porcentaje):
    """Regla relativa: marca como iguana el `porcentaje` % de píxeles válidos con mayor puntaje de la foto.
    No depende de la escala del puntaje, así que sirve aunque una foto nueva (otra cámara, otra luz)
    tenga puntajes más bajos en general. Devuelve la máscara booleana y el umbral de esa foto."""
    u = float(np.quantile(mapa[valido], 1 - porcentaje / 100))
    return (mapa >= u) & valido, u


def umbral_f1(y, puntaje):
    """Umbral con mayor F1 de la clase iguana, con todos los píxeles juntos."""
    from sklearn.metrics import precision_recall_curve
    pr, rc, umbrales = precision_recall_curve(y, puntaje)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    k = int(np.argmax(f1))
    return float(umbrales[k]), float(f1[k])


def puntaje(modelo, X):
    """Puntaje de iguana: probabilidad si el modelo la da; si no (SVM), la distancia a la frontera.
    La AUC solo necesita que el puntaje ordene bien los píxeles."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


# ---------------------------------------------------------------------------
# Validación cruzada: igual para todos los modelos
# ---------------------------------------------------------------------------
def separar_validacion_interna(datos, fotos, semilla, fraccion=0.2):
    """Separa ~20 % de los LUGARES de las fotos de entrenamiento como validación interna.
    La usa el MLP para sus curvas de error y para detenerse a tiempo, sin mirar el pliegue
    de validación (que solo sirve para medir)."""
    lugares = sorted(datos.tabla.loc[fotos, "lugar"].unique())
    g = np.random.default_rng(semilla)
    n_val = max(1, round(len(lugares) * fraccion))
    lug_val = set(g.choice(lugares, n_val, replace=False))
    interna = [n for n in fotos if datos.tabla.loc[n, "lugar"] in lug_val]
    resto = [n for n in fotos if datos.tabla.loc[n, "lugar"] not in lug_val]
    return resto, interna


def validacion_cruzada(nombre, crear_modelo, datos, params=None, validacion_interna=False, verbose=True):
    """Validación cruzada agrupada por lugar con los 5 pliegues del cuaderno 01.

    crear_modelo(): devuelve un modelo nuevo sin entrenar (fit y predict_proba o decision_function).
    En cada pliegue se entrena con la muestra de las fotos de entrenamiento y se calcula el puntaje
    de TODOS los píxeles válidos de las fotos de validación.
    validacion_interna=True (MLP): el modelo recibe fit(X, y, X_val, y_val) con lugares apartados
    de las fotos de entrenamiento; el pliegue de validación no se usa para entrenar.

    Métricas por pliegue: AUC-ROC y PR-AUC con todos los puntos de validación juntos."""
    pliegues = crear_pliegues(datos)
    filas_pliegue, filas_foto, mapas, historiales = [], [], {}, []
    for k, (ent, val) in enumerate(pliegues):
        t0 = time.time()
        modelo = crear_modelo()
        if validacion_interna:
            resto, interna = separar_validacion_interna(datos, ent, SEMILLA + k)
            Xe, ye = muestra_entrenamiento(datos, resto, semilla=SEMILLA + k)
            Xi, yi = muestra_entrenamiento(datos, interna, semilla=SEMILLA + 100 + k)
            modelo.fit(Xe, ye, Xi, yi)
        else:
            Xe, ye = muestra_entrenamiento(datos, ent, semilla=SEMILLA + k)
            modelo.fit(Xe, ye)
        historiales.append(getattr(modelo, "historial_", None))
        t_ent = time.time() - t0

        t0 = time.time()
        ys, ps = [], []
        for n in val:
            Xn, yn = puntos_validos(datos, n)
            pn = puntaje(modelo, Xn).astype(np.float32)
            ys.append(yn)
            ps.append(pn)
            mapa = np.full(datos.validos[n].shape, np.nan, np.float32)
            mapa[datos.validos[n]] = pn
            mapas[n] = mapa
            filas_foto.append({"numero": n, "lugar": datos.tabla.loc[n, "lugar"], "pliegue": k,
                               "auc_roc": auc_roc(yn, pn), "pr_auc": pr_auc(yn, pn),
                               "pct_iguana": float(yn.mean() * 100)})
        t_pred = time.time() - t0
        y_all, p_all = np.concatenate(ys), np.concatenate(ps)
        filas_pliegue.append({"pliegue": k,
                              "lugares_val": ", ".join(sorted(datos.tabla.loc[val, "lugar"].unique())),
                              "fotos_val": len(val), "filas_entrenamiento": len(ye),
                              "auc_roc": auc_roc(y_all, p_all), "pr_auc": pr_auc(y_all, p_all),
                              "seg_entrenar": round(t_ent, 1), "seg_predecir": round(t_pred, 1)})
        if verbose:
            print(f"  [{nombre}] pliegue {k}: AUC-ROC {filas_pliegue[-1]['auc_roc']:.3f}  "
                  f"PR-AUC {filas_pliegue[-1]['pr_auc']:.3f}  ({t_ent:.0f} s entrenar, {t_pred:.0f} s predecir)")

    por_pliegue = pd.DataFrame(filas_pliegue)
    resumen = {"modelo": nombre,
               "auc_roc_media": por_pliegue["auc_roc"].mean(), "auc_roc_de": por_pliegue["auc_roc"].std(ddof=1),
               "pr_auc_media": por_pliegue["pr_auc"].mean(), "pr_auc_de": por_pliegue["pr_auc"].std(ddof=1),
               "seg_entrenar_media": por_pliegue["seg_entrenar"].mean(),
               "seg_predecir_media": por_pliegue["seg_predecir"].mean(),
               "params": json.dumps(params, default=str, ensure_ascii=False) if params else ""}
    print(f"[{nombre}] {resumen['params']}  AUC-ROC {resumen['auc_roc_media']:.3f} ± {resumen['auc_roc_de']:.3f}   "
          f"PR-AUC {resumen['pr_auc_media']:.3f} ± {resumen['pr_auc_de']:.3f}")
    return {"resumen": resumen, "params": params, "por_pliegue": por_pliegue,
            "por_foto": pd.DataFrame(filas_foto), "mapas": mapas, "historiales": historiales}


def buscar_hiperparametros(nombre, crear_modelo, rejilla_params, datos, validacion_interna=False):
    """Prueba cada combinación de `rejilla_params` (lista de diccionarios) con la MISMA validación
    cruzada y se queda con la de mayor AUC-ROC media. crear_modelo(**params) devuelve el modelo.

    Guarda en BIOS_resultados/modelos/<nombre>/:
      busqueda.csv                    todas las combinaciones probadas
      metricas_por_pliegue.csv        de la mejor combinación
      metricas_por_foto.csv           de la mejor combinación
      puntajes_fuera_de_pliegue.npz   mapas de puntaje de la mejor (para umbral e IoU en el cuaderno 10)
      config.json                     resumen y parámetros de la mejor
    y agrega la fila del modelo a BIOS_resultados/resultados_modelos.csv."""
    resultados = []
    for i, p in enumerate(rejilla_params, 1):
        print(f"Combinación {i}/{len(rejilla_params)}")
        resultados.append(validacion_cruzada(nombre, lambda p=p: crear_modelo(**p), datos, params=p,
                                             validacion_interna=validacion_interna))
    busqueda = pd.DataFrame([r["resumen"] for r in resultados])
    mejor = resultados[int(busqueda["auc_roc_media"].values.argmax())]

    carpeta = RUTA_MODELOS / nombre_carpeta(nombre)
    carpeta.mkdir(parents=True, exist_ok=True)
    busqueda.to_csv(carpeta / "busqueda.csv", index=False)
    mejor["por_pliegue"].to_csv(carpeta / "metricas_por_pliegue.csv", index=False)
    mejor["por_foto"].to_csv(carpeta / "metricas_por_foto.csv", index=False)
    np.savez_compressed(carpeta / "puntajes_fuera_de_pliegue.npz", **mejor["mapas"])
    guardar_json(carpeta / "config.json", {**mejor["resumen"], "params": mejor["params"],
                                           "combinaciones_probadas": len(rejilla_params),
                                           "iguana_por_foto": IGUANA_POR_FOTO, "fondo_por_foto": FONDO_POR_FOTO})
    registrar_resultado({**mejor["resumen"], "combinaciones_probadas": len(rejilla_params)})
    print(f"\nMejor: {mejor['params']}  ->  AUC-ROC {mejor['resumen']['auc_roc_media']:.3f}")
    return busqueda, mejor, resultados


def nombre_carpeta(nombre):
    import unicodedata
    s = unicodedata.normalize("NFKD", nombre).encode("ascii", "ignore").decode()
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def registrar_resultado(resumen):
    """Agrega (o reemplaza) la fila del modelo en resultados_modelos.csv."""
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    fila = pd.DataFrame([resumen])
    if CSV_RESULTADOS.exists():
        viejo = pd.read_csv(CSV_RESULTADOS)
        fila = pd.concat([viejo[viejo["modelo"] != resumen["modelo"]], fila], ignore_index=True)
    fila.to_csv(CSV_RESULTADOS, index=False)


def grafico_pliegues(busqueda, por_pliegue, titulo, ruta=None):
    """Izquierda: AUC-ROC media ± DE de cada combinación. Derecha: AUC-ROC y PR-AUC por pliegue de la mejor."""
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    etiquetas = [str(p)[:45] for p in busqueda["params"]]
    a1.barh(range(len(busqueda)), busqueda["auc_roc_media"], xerr=busqueda["auc_roc_de"], color="#4C72B0")
    a1.set_yticks(range(len(busqueda)), etiquetas, fontsize=7)
    a1.axvline(0.5, color="gray", ls="--", lw=1)
    a1.set_xlabel("AUC-ROC (media ± DE, 5 pliegues)"); a1.set_title("Combinaciones probadas")
    x = np.arange(len(por_pliegue))
    a2.bar(x - 0.2, por_pliegue["auc_roc"], 0.4, label="AUC-ROC", color="#4C72B0")
    a2.bar(x + 0.2, por_pliegue["pr_auc"], 0.4, label="PR-AUC", color="#DD8452")
    a2.set_xticks(x, [f"P{k}" for k in por_pliegue["pliegue"]]); a2.set_ylim(0, 1)
    a2.set_title("Mejor combinación, por pliegue"); a2.legend()
    fig.suptitle(titulo); plt.tight_layout()
    if ruta is not None:
        plt.savefig(ruta, dpi=120)
    plt.show()


# ---------------------------------------------------------------------------
# MLP con dropout después de cada capa oculta (PyTorch, CPU)
# ---------------------------------------------------------------------------
class MLPDropout:
    """Red neuronal densa: [Lineal -> ReLU -> Dropout] por cada capa oculta, y una salida.

    Cada capa oculta lleva su propio Dropout. Las entradas se estandarizan con la media y la
    desviación del entrenamiento. Se entrena con Adam y entropía cruzada binaria (con peso para
    equilibrar iguana y fondo). En cada época se guarda la pérdida de entrenamiento y la de
    validación interna (historial_), y se para cuando la de validación deja de bajar durante
    `paciencia` épocas, quedándose con los pesos de la mejor época."""

    def __init__(self, capas=(256, 128, 64), dropout=0.3, lr=1e-3, decaimiento=1e-4,
                 lote=2048, max_epocas=100, paciencia=10, semilla=SEMILLA):
        self.capas, self.dropout, self.lr, self.decaimiento = tuple(capas), dropout, lr, decaimiento
        self.lote, self.max_epocas, self.paciencia, self.semilla = lote, max_epocas, paciencia, semilla

    def _red(self, n_entradas):
        import torch.nn as nn
        bloques, previo = [], n_entradas
        for n in self.capas:
            bloques += [nn.Linear(previo, n), nn.ReLU(), nn.Dropout(self.dropout)]
            previo = n
        bloques.append(nn.Linear(previo, 1))
        return nn.Sequential(*bloques)

    def _perdida_media(self, X, y, fn_perdida):
        import torch
        self.red_.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(X), 16384):
                total += fn_perdida(self.red_(X[i:i + 16384]).squeeze(1), y[i:i + 16384]).item() * len(X[i:i + 16384])
        return total / len(X)

    def fit(self, X, y, X_val=None, y_val=None):
        import copy
        import torch
        torch.manual_seed(self.semilla)
        g = np.random.default_rng(self.semilla)
        self.media_ = X.mean(0)
        self.de_ = X.std(0) + 1e-6
        Xt = torch.tensor((X - self.media_) / self.de_, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        hay_val = X_val is not None
        if hay_val:
            Xv = torch.tensor((X_val - self.media_) / self.de_, dtype=torch.float32)
            yv = torch.tensor(y_val, dtype=torch.float32)

        self.red_ = self._red(X.shape[1])
        peso_pos = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32)
        fn_perdida = torch.nn.BCEWithLogitsLoss(pos_weight=peso_pos)
        opt = torch.optim.Adam(self.red_.parameters(), lr=self.lr, weight_decay=self.decaimiento)

        self.historial_ = {"epoca": [], "perdida_entrenamiento": [], "perdida_validacion": []}
        mejor, mejor_estado, sin_mejora = np.inf, None, 0
        for epoca in range(1, self.max_epocas + 1):
            self.red_.train()
            orden = g.permutation(len(Xt))
            suma = 0.0
            for i in range(0, len(orden), self.lote):
                idx = torch.as_tensor(orden[i:i + self.lote])
                opt.zero_grad()
                perdida = fn_perdida(self.red_(Xt[idx]).squeeze(1), yt[idx])
                perdida.backward()
                opt.step()
                suma += perdida.item() * len(idx)
            p_ent = suma / len(Xt)       # con dropout activo, como se entrenó
            p_val = self._perdida_media(Xv, yv, fn_perdida) if hay_val else np.nan
            self.historial_["epoca"].append(epoca)
            self.historial_["perdida_entrenamiento"].append(p_ent)
            self.historial_["perdida_validacion"].append(p_val)
            if hay_val:
                if p_val < mejor - 1e-4:
                    mejor, mejor_estado, sin_mejora = p_val, copy.deepcopy(self.red_.state_dict()), 0
                    self.mejor_epoca_ = epoca
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.paciencia:
                        break
        if mejor_estado is not None:
            self.red_.load_state_dict(mejor_estado)
        else:
            self.mejor_epoca_ = epoca
        return self

    def predict_proba(self, X):
        import torch
        self.red_.eval()
        Xt = torch.tensor((X - self.media_) / self.de_, dtype=torch.float32)
        salida = []
        with torch.no_grad():
            for i in range(0, len(Xt), 65536):
                salida.append(torch.sigmoid(self.red_(Xt[i:i + 65536]).squeeze(1)).numpy())
        p = np.concatenate(salida)
        return np.column_stack([1 - p, p])


def grafico_curvas_error(historiales, titulo, ruta=None):
    """Pérdida de entrenamiento y de validación interna por época, una línea por pliegue."""
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, len(historiales), figsize=(3.4 * len(historiales), 3), sharey=True)
    for k, (ax, h) in enumerate(zip(np.atleast_1d(ejes), historiales)):
        ax.plot(h["epoca"], h["perdida_entrenamiento"], label="entrenamiento")
        ax.plot(h["epoca"], h["perdida_validacion"], label="validación interna")
        mejor = int(np.nanargmin(h["perdida_validacion"])) + 1
        ax.axvline(mejor, color="gray", ls=":", lw=1)
        ax.set_title(f"Pliegue {k} (mejor época {mejor})", fontsize=9); ax.set_xlabel("época")
    np.atleast_1d(ejes)[0].set_ylabel("pérdida (entropía cruzada)")
    np.atleast_1d(ejes)[0].legend(fontsize=8)
    fig.suptitle(titulo); plt.tight_layout()
    if ruta is not None:
        plt.savefig(ruta, dpi=120)
    plt.show()


# ---------------------------------------------------------------------------
# Modelo final: entrenar el elegido en el cuaderno 10
# ---------------------------------------------------------------------------
RUTA_MODELO_FINAL = RUTA_RESULTADOS / "modelo_final"


def crear_modelo(nombre, **params):
    """Crea el modelo `nombre` con `params`, con la MISMA configuración de los cuadernos 03 a 09.
    La usan el cuaderno 11 (modelo final), el 12 y la interfaz."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    if nombre == "Regresión logística":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000))
    if nombre == "Árbol de decisión":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=20, random_state=SEMILLA)
    if nombre == "Random Forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, max_features=params["max_features"],
                                      min_samples_leaf=params["min_samples_leaf"], n_jobs=-1, random_state=SEMILLA)
    if nombre == "Gradient Boosting":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=params["max_depth"], learning_rate=params["learning_rate"],
                             subsample=0.8, colsample_bytree=0.5, tree_method="hist", device="cpu",
                             n_jobs=-1, random_state=SEMILLA)
    if nombre == "Naive Bayes":
        from sklearn.naive_bayes import GaussianNB
        nb = GaussianNB(var_smoothing=params["var_smoothing"])
        if params["transformar"]:
            return make_pipeline(QuantileTransformer(output_distribution="normal", subsample=200_000,
                                                     random_state=SEMILLA), nb)
        return nb
    if nombre == "SVM":
        from sklearn.kernel_approximation import Nystroem
        from sklearn.svm import LinearSVC
        return make_pipeline(StandardScaler(),
                             Nystroem(kernel="rbf", gamma=params["gamma"], n_components=300, random_state=SEMILLA),
                             LinearSVC(C=params["C"], dual=False, max_iter=5000))
    if nombre == "MLP con dropout":
        return MLPDropout(capas=tuple(params["capas"]), dropout=params["dropout"], max_epocas=100, paciencia=10)
    raise ValueError(f"Modelo desconocido: {nombre}")


def muestra_final(datos, fotos, semilla=SEMILLA):
    """Muestra para el modelo final: TODOS los píxeles de iguana de las fotos de desarrollo y
    fondo al azar en la misma proporción iguana:fondo que tuvo la muestra de la validación cruzada.

    No se usan todos los píxeles de fondo porque son ~24 millones de filas x 282 columnas (~27 GB):
    no caben en memoria. Mantener la proporción hace que los puntajes del modelo final queden en la
    misma escala que los de la validación cruzada, así el umbral elegido en el cuaderno 10 sigue valiendo."""
    g = np.random.default_rng(semilla)
    n_ig_cv = sum(min(int((datos.mascaras[n] & datos.validos[n]).sum()), IGUANA_POR_FOTO) for n in fotos)
    n_fo_cv = sum(min(int((~datos.mascaras[n] & datos.validos[n]).sum()), FONDO_POR_FOTO) for n in fotos)
    razon = n_fo_cv / n_ig_cv                      # filas de fondo por cada fila de iguana en la CV
    n_ig_total = sum(int((datos.mascaras[n] & datos.validos[n]).sum()) for n in fotos)
    fondo_por_foto = int(round(n_ig_total * razon / len(fotos)))
    Xs, ys = [], []
    for n in fotos:
        v, m = datos.validos[n], datos.mascaras[n]
        iguana = np.flatnonzero((m & v).ravel())
        fondo = np.flatnonzero((~m & v).ravel())
        fondo = g.choice(fondo, min(len(fondo), fondo_por_foto), replace=False)
        planos = np.asarray(datos.X[n]).reshape(-1, len(datos.nombres))
        Xs.append(planos[np.concatenate([iguana, fondo])])
        ys.append(np.concatenate([np.ones(len(iguana)), np.zeros(len(fondo))]))
    X = np.nan_to_num(np.vstack(Xs).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    info = {"razon_fondo_iguana_cv": razon, "fondo_por_foto": fondo_por_foto,
            "filas_iguana": int(n_ig_total), "filas_fondo": int(len(X) - n_ig_total),
            "filas_iguana_en_cv_por_pliegue_aprox": int(n_ig_cv * 4 / 5)}
    return X, np.concatenate(ys).astype(int), info


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def guardar_json(ruta, datos):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")


def leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def guardar_entorno():
    """Versiones de Python y librerías en BIOS_resultados/entorno.txt."""
    from importlib.metadata import version, PackageNotFoundError
    libs = ["numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "xgboost", "pyradiomics",
            "SimpleITK", "PyWavelets", "torch", "matplotlib", "pillow", "joblib"]
    lineas = [f"python {platform.python_version()}", f"sistema {platform.platform()}"]
    for lib in libs:
        try:
            lineas.append(f"{lib} {version(lib)}")
        except PackageNotFoundError:
            pass
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    (RUTA_RESULTADOS / "entorno.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return lineas
