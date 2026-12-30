# Segmentación de iguanas camufladas con modelos clásicos de ML

Proyecto de Aprendizaje de Máquinas (ESPOL, 2026): Melissa Cobos y Keyla Franco.

Se segmentan iguanas, píxel por píxel, en las 148 fotos del dataset BIOS ([Kaggle `hvelesaca/iguanadataset`, versión 3](https://www.kaggle.com/datasets/hvelesaca/iguanadataset)). Se usan modelos clásicos (regresión logística, árbol, Random Forest, Gradient Boosting, k-NN y Naive Bayes) sobre 45 entradas por píxel de color, textura y entorno. La división de los datos se hizo **por lugares físicos**, para que ninguna escena aparezca a la vez en entrenamiento y en prueba.

## Estructura

```
├── 01_analisis_y_particion.ipynb   análisis, lugares y partición
├── 02_seleccion_modelos.ipynb      fases 0 y A: características, validación cruzada,
│                                   búsqueda y elección del modelo
├── 03_prueba_final.ipynb           fases B y C: reentrenamiento y prueba única
├── funciones.py                    funciones comunes de los cuadernos 02 y 03 y de la interfaz
├── interfaz.py                     interfaz para probar el modelo (Streamlit)
├── preparar_hf_space.py            prepara y sube la interfaz a Hugging Face Spaces
├── requirements.txt                versiones de las librerías
├── environment.yml                 entorno de Miniconda (iguanas-ml)
├── BIOS_por_escenas/
│   ├── particion_escenas.csv       lugar, pliegue y conjunto de cada foto
│   ├── revision_bordes.csv         revisión de las franjas negras
│   ├── catalogo.csv                catálogo del datalake: lugar, partición, md5 y huella de cada foto
│   ├── figuras_revision/           figuras de la revisión de lugares
│   └── BIOS_RGB/{train,val,test}/{Imgs,GT}   fotos y máscaras (no se suben a GitHub)
├── caracteristicas/                45 características por foto (se calculan una sola vez; no se suben)
├── BIOS_resultados/
│   ├── entorno.txt                 versiones de librerías (pip freeze)
│   ├── resultados_experimentos.csv una fila por experimento: nombre, fecha, semilla,
│   │                               IoU y Dice por pliegue y tiempos
│   ├── seleccion/<experimento>/    config.json, metricas_por_imagen.csv y curvas.png
│   ├── comparacion_modelos.xlsx    IoU y Dice de todos los modelos frente a regresión logística
│   ├── config_final.json           decisión del cuaderno 02; la lee el 03
│   ├── modelo_final.joblib         modelo de la fase B (no se sube a GitHub)
│   └── prueba_final/               métricas por foto y por lugar, figuras y registro
│                                   de la única ejecución
├── BIOS_subidas/                   fotos subidas en la interfaz con su máscara predicha
│                                   y registro_subidas.csv (no se suben a GitHub)
└── hf_space/                       Space de Hugging Face (Docker + Streamlit)
```

## Instalación (Miniconda)

```bash
conda env create -f environment.yml
conda activate iguanas-ml
python -m ipykernel install --user --name iguanas-ml --display-name "Python (iguanas-ml)"
```

**PyRadiomics.** No hay versión compilada para Python 3.11 en Windows, así que `pip install pyradiomics` falla. Se compila con las herramientas de C++ de Visual Studio (Build Tools 2022, carga de trabajo "Desarrollo de escritorio con C++"). En una terminal `cmd`, con el entorno ya creado:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set DISTUTILS_USE_SDK=1
set MSSdk=1
conda activate iguanas-ml
python -m pip install --no-build-isolation pyradiomics==3.0.1
```

PyRadiomics no usa GPU; la extracción se acelera repartiendo las fotos entre los núcleos de la CPU. En Linux o macOS basta con `pip install --no-build-isolation pyradiomics==3.0.1`.

## Orden de ejecución

1. **`01_analisis_y_particion.ipynb`**: descarga la versión 3 del dataset con `kagglehub` (no hace falta cuenta de Kaggle) y crea `BIOS_por_escenas/`: 16 lugares, 129 fotos de desarrollo en 5 pliegues y 19 de prueba (4 lugares).
2. **`02_seleccion_modelos.ipynb`**: calcula las características (una sola vez) y hace la validación cruzada agrupada por lugar de los 6 modelos, la búsqueda de hiperparámetros de los 2 mejores y la limpieza de la máscara. Escribe `config_final.json`. Solo usa las fotos de desarrollo. La primera ejecución tarda bastante; las siguientes leen los experimentos de disco.
3. **`03_prueba_final.ipynb`**:
   - Fase B: entrena el modelo elegido con todo el desarrollo y lo guarda en `modelo_final.joblib`.
   - Fase C: prueba única en las 19 fotos de prueba. Está bloqueada hasta poner `EJECUTAR_PRUEBA = True` y no se repite si ya existe `prueba_final/registro.json`.

**GPU.** Gradient Boosting se entrena con XGBoost en una GPU NVIDIA si la hay (se detecta sola; sin GPU usa la CPU con los mismos parámetros). Los otros cinco modelos son de scikit-learn, que no usa GPU. Random Forest se probó en GPU con XGBoost y fue más lento que scikit-learn con 16 núcleos, por eso se queda en CPU. El modelo final se guarda listo para predecir en CPU, así la interfaz y Hugging Face no necesitan GPU.

**Mejoras contra los falsos positivos (fase A2b).** Los modelos base marcan cerca del 8 % de cada foto cuando la iguana ocupa el 1 %. `funciones.SegmentadorMejorado` (Gradient Boosting en GPU) agrega tres mejoras, que se evalúan de a una:
1. muestreo realista del fondo (3000 : 15 000 por foto) y 5000 *negativos difíciles* por foto, elegidos con mapas fuera de muestra;
2. contexto en dos etapas (*auto-context*): la etapa 2 usa el mapa de probabilidad de la etapa 1 en el entorno de cada píxel;
3. entradas relativas a la foto: las 45 entradas estandarizadas con la media y la desviación de su propia foto.

**Comparación de métricas.** Al final del cuaderno 02 se genera `BIOS_resultados/comparacion_modelos.xlsx`: IoU y Dice (media ± desviación entre pliegues) de todos los modelos, la diferencia y la mejora % frente a la regresión logística, y en cuántos pliegues la superan.

Cada cuaderno se puede ejecutar en Jupyter (`jupyter lab`) o en VS Code con el kernel *Python (iguanas-ml)*.

## Interfaz

```bash
conda activate iguanas-ml
streamlit run interfaz.py
```

Permite elegir una foto del dataset o subir una imagen propia, cambiar el umbral y la limpieza, y ver la probabilidad, la máscara predicha y, si hay máscara humana, IoU y Dice. Las fotos de prueba solo aparecen después de la prueba final.

Con una imagen propia, la interfaz la compara con `catalogo.csv` y avisa si ya está en el dataset y en qué partición. Con el botón *Guardar* queda en `BIOS_subidas/` (ver Datalake).

## Datalake

El flujo del proyecto es: **se sube una foto nueva → el modelo la segmenta**. Los datos se organizan en cuatro zonas:

| Zona | Carpeta | Contenido | Quién la escribe |
|---|---|---|---|
| Cruda | caché de `kagglehub` | dataset original, versión 3 fija; no se modifica | descarga del cuaderno 01 |
| Curada | `BIOS_por_escenas/` | fotos y máscaras por partición, `particion_escenas.csv`, `catalogo.csv` | cuaderno 01 |
| Derivada | `caracteristicas/`, `BIOS_resultados/` | 45 características por foto, experimentos, modelo final, prueba | cuadernos 02 y 03 |
| Subidas | `BIOS_subidas/` | `Imgs/<md5>`, `Pred/<md5>.png`, `registro_subidas.csv` | interfaz |

**Catálogo (`catalogo.csv`).** Una fila por foto: número, archivo, lugar, pliegue, partición nueva y original, md5, huella visual de 256 bits, tamaño original, % de iguana, % de píxeles válidos y fuente. Es la tabla que documenta la división: cada lugar está entero en un solo pliegue o en prueba.

**Evidencia de que no hay fotos repetidas** (cuaderno 01, sección 7.3, con `assert`):
- 148 md5 distintos: ningún archivo está dos veces.
- Ninguna pareja de fotos tiene 10 o menos bits distintos en la huella visual: no hay una misma toma recomprimida o redimensionada. La pareja más cercana (040 y 041) difiere en 14 bits y es del mismo lugar, en la misma partición.
- Fotos seguidas del mismo lugar sí existen; por eso la división es por lugar físico y se comprueba que ningún lugar quede en dos particiones (secciones 6 y 7.1).

**Fotos subidas.** Cada foto se identifica por su md5, así que subirla dos veces no la duplica. El registro guarda fecha, archivo original, modelo, umbral, limpieza, % de iguana y si coincide con una foto del dataset (`exacta`, `casi igual` o `nueva`). Las subidas **no entran** al entrenamiento ni a la prueba. Para usarlas en una versión futura hay que:
1. anotar su máscara a mano (la predicha no sirve como verdad);
2. asignarles un lugar: si es un lugar que ya existe, la foto va a la partición de ese lugar; si es nuevo, el lugar completo puede ir a desarrollo o a prueba, pero nunca repartido;
3. volver a ejecutar los cuadernos con una nueva versión del catálogo.

En el Space de Hugging Face no se guardan subidas: el disco es temporal y la demo es pública.

## Hugging Face

La carpeta `hf_space/` es un Space de tipo Docker que ejecuta la misma interfaz. Después de la fase B del cuaderno 03:

```bash
hf auth login                                    # una sola vez, con un token de escritura
python preparar_hf_space.py usuario/nombre-del-space
```

El script copia `funciones.py`, `interfaz.py`, el modelo y la configuración a `hf_space/` y lo sube. En el Space solo está la opción de subir una imagen, porque las fotos del dataset no se redistribuyen.

## Reproducibilidad

- Dataset fijado en la versión 3 de Kaggle; librerías fijadas en `requirements.txt` y registradas en `BIOS_resultados/entorno.txt`.
- Semilla 42 en el muestreo de píxeles y en los modelos.
- Pliegues fijos (columna `fold` de `particion_escenas.csv`, hechos con `GroupKFold`).
