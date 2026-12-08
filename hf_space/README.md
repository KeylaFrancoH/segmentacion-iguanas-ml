---
title: Segmentación de iguanas camufladas
emoji: 🦎
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 8501
pinned: false
short_description: Segmentación de iguanas con modelos clásicos de ML
---

# Segmentación de iguanas camufladas

Proyecto de Aprendizaje de Máquinas (ESPOL, 2026): Melissa Cobos y Keyla Franco.

Sube una foto y el modelo marca, píxel por píxel, dónde está la iguana. El modelo es un clasificador clásico (sin redes neuronales) que usa 45 entradas por píxel: color (RGB, HSV, Lab), textura (LBP, Gabor, variación local) y el color del entorno.

- La foto se lleva a 512×384 px, la resolución con la que se entrenó el modelo.
- Los bordes negros del registro se excluyen (máscara de validez).
- Puedes cambiar el umbral de probabilidad y activar la limpieza de la máscara.
- Si subes también la máscara humana (blanco = iguana), la app calcula IoU y Dice.

Datos: [BIOS / iguanadataset en Kaggle](https://www.kaggle.com/datasets/hvelesaca/iguanadataset) (versión 3).
