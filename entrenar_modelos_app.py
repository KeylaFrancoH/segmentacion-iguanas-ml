"""Entrena los modelos empatados del cuaderno 10 con las 129 fotos de desarrollo, para la interfaz.

    python entrenar_modelos_app.py            # entrena y calcula las características de imagenes_nuevas/

- Solo usa fotos de desarrollo: las 19 de prueba no se leen.
- Misma receta que la validación cruzada (hasta 3000 píxeles de iguana y 3000 de fondo por foto), así
  el σ del suavizado y el porcentaje por foto de cada modelo del cuaderno 10 siguen valiendo. El MLP aparta ~20 % de los lugares
  para detenerse a tiempo, igual que en la validación cruzada.
- Guarda cada modelo en BIOS_resultados/modelos_app/<modelo>/ (modelo.joblib y config.json).
- Después calcula las características de las fotos de imagenes_nuevas/ (caracteristicas/nuevas/).
- Si un modelo ya está entrenado no se reentrena: solo se actualizan σ y porcentaje en su config.json
  (el suavizado y el porcentaje se aplican después del modelo, no cambian el entrenamiento).
"""
import sys
import time

import joblib
import pandas as pd

import funciones as F

RUTA_APP = F.RUTA_RESULTADOS / "modelos_app"


def entrenar_empatados():
    comp = pd.read_csv(F.RUTA_RESULTADOS / "comparacion" / "tabla_comparacion.csv")
    empatados = comp[comp["empatado"]]
    datos = F.cargar_datos()                          # solo desarrollo
    fotos = list(datos.tabla.index)
    assert len(fotos) == 129 and (datos.tabla["conjunto"] == "desarrollo").all()
    X, y = F.muestra_entrenamiento(datos, fotos)
    print(f"Muestra: {len(y):,} filas ({y.sum():,} de iguana)", flush=True)
    filas = []
    for _, r in empatados.iterrows():
        params = F.json.loads(r["params"])
        carpeta = RUTA_APP / F.nombre_carpeta(r["modelo"])
        if (carpeta / "modelo.joblib").exists():
            cfg = F.leer_json(carpeta / "config.json")
            cfg.pop("umbral", None)
            cfg.update({"sigma": int(r["sigma"]), "porcentaje": float(r["porcentaje"]),
                        "auc_roc_media_cv": float(r["auc_roc_media"])})
            F.guardar_json(carpeta / "config.json", cfg)
            print(f"{r['modelo']}: ya entrenado (sigma y porcentaje actualizados)", flush=True)
            continue
        modelo = F.crear_modelo(r["modelo"], **params)
        t0 = time.time()
        if r["modelo"] == "MLP con dropout":
            resto, interna = F.separar_validacion_interna(datos, fotos, F.SEMILLA)
            Xe, ye = F.muestra_entrenamiento(datos, resto)
            Xi, yi = F.muestra_entrenamiento(datos, interna, semilla=F.SEMILLA + 100)
            modelo.fit(Xe, ye, Xi, yi)
            del Xe, Xi
        else:
            modelo.fit(X, y)
        seg = time.time() - t0
        carpeta.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo, carpeta / "modelo.joblib")
        F.guardar_json(carpeta / "config.json",
                       {"modelo": r["modelo"], "params": params, "sigma": int(r["sigma"]), "porcentaje": float(r["porcentaje"]),
                        "auc_roc_media_cv": float(r["auc_roc_media"]), "fotos_entrenamiento": len(fotos),
                        "filas_entrenamiento": int(len(y)), "segundos_entrenar": round(seg, 1),
                        "caracteristicas": datos.nombres})
        filas.append({"modelo": r["modelo"], "segundos": round(seg, 1)})
        print(f"{r['modelo']}: entrenado en {seg / 60:.1f} min", flush=True)
    return pd.DataFrame(filas)


def caracteristicas_nuevas(n_jobs=6):
    from joblib import Parallel, delayed
    ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    fotos = sorted(p for p in F.RUTA_IMAGENES_NUEVAS.iterdir() if p.suffix.lower() in ext)
    t0 = time.time()
    res = Parallel(n_jobs=min(n_jobs, len(fotos)), verbose=5)(
        delayed(F.caracteristicas_archivo)(p, F.RUTA_CARACT / "nuevas" / f"{p.stem}.npz") for p in fotos)
    print(f"Características de {len(fotos)} imágenes nuevas: {(time.time() - t0) / 60:.1f} min", flush=True)
    for p, (_, s) in zip(fotos, res):
        print(f"  {p.name}: {s:.0f} s", flush=True)


if __name__ == "__main__":
    print(entrenar_empatados())
    if "--sin-nuevas" not in sys.argv:
        caracteristicas_nuevas()
