# Parte 0. Preparar el entorno y verificar que todo esté bien

Al terminar esta parte tendrás: la carpeta del proyecto, un entorno de Python
con `pyzed`, YOLO y PyTorch con GPU, y la certeza de que todo funciona.

> Los comandos son para **Ubuntu** (laptop o Jetson). Si usas **Windows**, mira
> el recuadro al final de esta parte.

## 0.1 Verificar la GPU

```bash
nvidia-smi
```

✅ **Debe mostrar** una tabla con tu GPU (por ejemplo *NVIDIA GeForce RTX 4060 Laptop GPU*) y la versión del driver.
❌ Si dice `command not found`, falta instalar el driver de NVIDIA.

## 0.2 Verificar que la computadora ve la ZED 2i

Conecta la cámara a un puerto **USB 3** (normalmente azul o marcado "SS").

```bash
lsusb | grep -i 2b03
```

✅ **Debe aparecer** al menos una línea con `2b03` (el fabricante, Stereolabs).
❌ Si no sale nada: cambia de puerto o de cable.

## 0.3 Verificar el ZED SDK

```bash
ls /usr/local/zed
```

✅ **Debe listar** carpetas como `tools`, `lib`, `include` y el archivo `get_python_api.py`.

Abre ZED Explorer para ver la cámara:

```bash
/usr/local/zed/tools/ZED_Explorer
```

✅ **Debe abrirse** una ventana con la imagen de las dos cámaras. Ciérrala antes de seguir (solo un programa puede usar la cámara a la vez).

Si algo falla, el diagnóstico del SDK te dice qué:

```bash
/usr/local/zed/tools/ZED_Diagnostic
```

## 0.4 Crear la carpeta del proyecto

Elige **una** opción:

**Opción A: clonar el repositorio** (todos los archivos ya vienen hechos):

```bash
cd ~
git clone https://github.com/felixherrera2196/Estereo-segmentaci-n.git Estereo-segmentacion
cd Estereo-segmentacion
```

**Opción B: desde cero** (vas creando cada archivo conforme avanzas el tutorial):

```bash
cd ~
mkdir -p Estereo-segmentacion/{estereo_seg,scripts,tests,ros2,configs}
cd Estereo-segmentacion
```

✅ **Verifica** que estás en la carpeta correcta:

```bash
pwd && ls
```

> **Importante:** todos los comandos del tutorial se corren desde esta carpeta (la raíz del proyecto).

## 0.5 Crear el entorno virtual de Python

```bash
python3 --version
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

`--system-site-packages` deja que el entorno vea paquetes del sistema, como
`rclpy` de ROS 2 (lo usaremos en la Parte 6).

✅ **Verifica** que el entorno está activo:

```bash
which python
```

Debe terminar en `.../Estereo-segmentacion/venv/bin/python`. Además, tu terminal
mostrará `(venv)` al inicio de la línea.

> Cada vez que abras una terminal nueva, entra a la carpeta y corre `source venv/bin/activate`.

## 0.6 Instalar pyzed (la API de Python de la ZED)

Con el entorno activo:

```bash
python /usr/local/zed/get_python_api.py
```

✅ **Verifica:**

```bash
python -c "import pyzed.sl as sl; print('pyzed OK, SDK', sl.Camera.get_sdk_version())"
```

Debe imprimir `pyzed OK, SDK 5.x.x` (o la versión que tengas).

## 0.7 Instalar las demás librerías

### Archivo `requirements.txt`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls requirements.txt`.
- **Opción B (desde cero):** crea el archivo (`code requirements.txt` o `nano requirements.txt`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>requirements.txt</code></summary>

```text
ultralytics>=8.3
opencv-python
numpy
matplotlib
# pyzed se instala con el script get_python_api.py del ZED SDK (ver docs/00_preparar_entorno.md)
```

</details>

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

✅ **Verifica PyTorch con GPU:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Debe imprimir `True` y el nombre de tu GPU.
❌ Si imprime `False`, instala PyTorch con CUDA siguiendo el selector de
https://pytorch.org/get-started/locally/ y vuelve a verificar.

✅ **Verifica Ultralytics:**

```bash
yolo checks
```

Muestra la versión de Ultralytics, Python, PyTorch y la GPU detectada.

## 0.8 Archivo .gitignore (solo Opción B)

Evita subir a GitHub videos, modelos y resultados, que pesan mucho.

### Archivo `.gitignore`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls .gitignore`.
- **Opción B (desde cero):** crea el archivo (`code .gitignore` o `nano .gitignore`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>.gitignore</code></summary>

```text
# Datos y resultados (pesan mucho)
datos/
salidas/
runs/
*.svo
*.svo2
*.pt
*.engine
*.onnx
*.npz

# Python
__pycache__/
*.pyc
.venv/
venv/
```

</details>

## ✅ Lista de verificación de la Parte 0

| Revisión | Comando | Resultado esperado |
|---|---|---|
| GPU | `nvidia-smi` | Aparece tu GPU |
| Cámara conectada | `lsusb \| grep -i 2b03` | Al menos una línea |
| ZED SDK | `/usr/local/zed/tools/ZED_Explorer` | Se ve la imagen |
| Entorno virtual | `which python` | Termina en `venv/bin/python` |
| pyzed | `python -c "import pyzed.sl"` | Sin errores |
| PyTorch + GPU | `python -c "import torch; print(torch.cuda.is_available())"` | `True` |
| Ultralytics | `yolo checks` | Sin errores |

## Si usas Windows

| Ubuntu | Windows (PowerShell) |
|---|---|
| `python3` | `python` |
| `source venv/bin/activate` | `venv\Scripts\activate` |
| `/usr/local/zed/get_python_api.py` | `"C:\Program Files (x86)\ZED SDK\get_python_api.py"` |
| `/usr/local/zed/tools/ZED_Explorer` | Menú Inicio → ZED Explorer |
| `lsusb` | Administrador de dispositivos |
| `mkdir -p a/{b,c}` | `mkdir a\b, a\c` |

Siguiente: [Parte 1. Conectar la ZED desde Python](01_conectar_zed.md)
