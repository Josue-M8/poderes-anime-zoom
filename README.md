# Poderes de anime para Zoom

Cámara virtual en Python que reconoce gestos de manos y cara y aplica efectos en vivo sobre tu video: teletransportación, clones, Kamehameha, Sharingan y otros.

## Cómo funciona
MediaPipe detecta manos, rostro y silueta; OpenCV y NumPy dibujan los efectos, y la imagen sale por la cámara virtual de OBS, que se elige en Zoom.

## Cómo usarla
Requisitos: Windows, Python, una cámara y OBS Studio (para la cámara virtual).
```
pip install opencv-python numpy mediapipe pyvirtualcam
python teletransportacion.py
```
Presiona `B` fuera del cuadro para capturar el fondo, `H` para ver los gestos y `Q` para salir. La lista de gestos está al inicio de `teletransportacion.py`.

Los modelos de `models/` son de Google MediaPipe. Proyecto de fans, sin relación con los autores de las series.
