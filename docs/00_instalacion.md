# Parte 0. Instalación

## 1. ZED SDK

1. Descarga el ZED SDK de la página de Stereolabs para tu sistema (Ubuntu, Windows o JetPack de tu Jetson).
2. Instálalo. Para la Jetson Thor se necesita **ZED SDK 5.1 o posterior** (JetPack 7).
3. Conecta la ZED 2i y abre **ZED Explorer** (viene con el SDK) para comprobar que se ve la imagen.

## 2. API de Python (pyzed)

El SDK trae un script que instala `pyzed` para tu versión de Python:

```bash
# Linux / Jetson
python3 /usr/local/zed/get_python_api.py

# Windows (en una terminal como administrador)
python "C:\Program Files (x86)\ZED SDK\get_python_api.py"
```

Prueba:

```bash
python3 -c "import pyzed.sl as sl; print('pyzed OK')"
```

## 3. Resto de librerías

```bash
pip install -r requirements.txt
```

> **Jetson:** instala primero el PyTorch para Jetson que publica NVIDIA y después `ultralytics`.
> Si haces `pip install ultralytics` directo, puede bajar un PyTorch sin soporte de GPU.

Comprueba que YOLO ve tu GPU:

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

Debe imprimir `True`.

## 4. Clonar el repositorio

```bash
git clone https://github.com/felixherrera2196/Estereo-segmentaci-n.git
cd Estereo-segmentaci-n
python tests/test_mapa.py   # debe decir "Todas las pruebas pasaron."
```

## Carpetas de trabajo

Los datos y resultados no se suben a GitHub (están en `.gitignore`):

```
datos/svo/          grabaciones .svo2
datos/imagenes/     imágenes extraídas
datos/dataset/      dataset exportado de Roboflow
runs/               entrenamientos de YOLO
salidas/            resultados (puntos, mapas, imágenes de revisión)
```

Siguiente: [Parte 1. Grabar](01_grabar.md)
