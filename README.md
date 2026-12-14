# Clasificador de personajes de Los Simpson: MLP frente a CNN

Este repositorio es una **comparativa entre dos redes neuronales** que identifican qué personaje de Los Simpson aparece en una imagen RGB: un **perceptrón multicapa (MLP)** y una **red neuronal convolucional (CNN)**. Las dos se entrenan y se evalúan con exactamente el mismo proceso, a 128 × 128 en la misma GPU (NVIDIA GeForce RTX 4060 Laptop): el mismo [dataset de 64 personajes](https://www.kaggle.com/datasets/diegopyll/los-simpsons-dataset), la misma partición, las mismas imágenes alteradas y parecidas, la misma imagen completa como entrada, el mismo bucle de entrenamiento, los mismos experimentos, el mismo criterio de acierto y los mismos KPIs. Así, la diferencia entre sus resultados se debe al modelo: el MLP recibe descriptores de color y textura elegidos a mano, calculados sobre la imagen; la CNN recibe la imagen y aprende sus propios filtros. Las cajas alrededor de cada personaje se ponen después, con el modelo ya entrenado.

<p align="center">
  <img src="images/logoLosSimpsons.png" alt="Logo de Los Simpson" width="480">
</p>

## En resumen

| | MLP | CNN |
|---|---|---|
| Carpeta | [PMC/](PMC/) | [CNN/](CNN/) |
| Qué recibe | 2.462 descriptores de color y textura de la imagen completa, calculados en la CPU; el modelo final usa los 370 de color | La imagen completa, de 128 × 128 × 3, sin aplanar |
| Cómo obtiene sus características | Elegidas a mano: histogramas HSV y Lab, LBP, Gabor y HOG | Aprendidas: filtros de 3 × 3 que recorren la imagen |
| Corrida con la imagen completa | GPU a 128 × 128, del 15-11-2026 (EP3) | GPU a 128 × 128, del 14-11-2026 (EP3) |
| Resultado en test, con la imagen completa | Accuracy 0,556, F1 macro 0,557 y ROC-AUC 0,940 (GS01) | **Accuracy 0,775, F1 macro 0,755 y ROC-AUC 0,987** (G4) |
| Cajas alrededor de cada personaje | Después de entrenar: `detectar_cajas.py --modelo mlp` | Después de entrenar: `detectar_cajas.py --modelo cnn` |
| Presentación de resultados | [presentacion_resultados_PMC.html](PMC/presentacion_resultados_PMC.html) | [presentacion_resultados_CNN.html](CNN/presentacion_resultados_CNN.html) |
| Informe técnico | [Informe de la EP3](PMC/docs/newDataset/Informe.md): el MLP optimizado y auditado; el [de la EP1](PMC/docs/oldDataset/Informe.md) usa el dataset anterior de 25 personajes | [Informe de la EP3](CNN/docs/newDataset/Informe.md): la CNN optimizada y auditada, y su comparación con el MLP |

## Entrega de la Evaluación Final Transversal (EFT)

Lo que pide la [pauta del EFT](docs/EFT_TLY1102_Instrucciones%20y%20Pauta_Presentaci%C3%B3n_Estudiante.pdf) (TLY1102, 40 %) y dónde está cada cosa:

| Entregable de la pauta | Dónde está |
|---|---|
| Notebook ejecutable con el desarrollo completo | Notebooks del [MLP](PMC/notebooks/LosSimpsons_GPU_4060M.ipynb) y de la [CNN](CNN/notebooks/LosSimpsons_GPU_4060M.ipynb), ejecutados de principio a fin y con sus salidas |
| Informe técnico en Markdown, con las 10 secciones mínimas | [docs/Informe_EFT.md](docs/Informe_EFT.md) ([PDF](docs/Informe_EFT.pdf)) |
| Presentación oral, con las fases de CRISP-DM | [presentacion_EFT.html](presentacion_EFT.html) |
| Evidencia de funcionamiento con predicciones sobre imágenes de prueba | [notebooks/Identificar_personaje.ipynb](notebooks/Identificar_personaje.ipynb), con la [ficha](docs/figuras/ficha_prototipo.png) y la [galería](docs/figuras/galeria_prototipo.jpg) |
| Anexo de trazabilidad: decisiones, pruebas y cambios | Anexo A del informe |
| Datos y archivos para volver a ejecutar sin modificaciones | Dataset en [Kaggle](https://www.kaggle.com/datasets/diegopyll/los-simpsons-dataset); modelos en el [Release `modelos-v1`](https://github.com/ByFlopp/LosSimpsons_DeepLearning/releases/tag/modelos-v1) |

| Criterio de la rúbrica | Evidencia principal |
|---|---|
| 1. Planteamiento integral del problema (15 %) | Informe §1 a §4: problema, propósito y alcance, KPIs, dataset elegido y por qué, variante propia y las 64 clases |
| 2. Preparación y trazabilidad de datos (15 %) | Informe §5, la tabla de criterios de autenticidad de §12 y el anexo A |
| 3. Implementación de modelos (20 %) | Informe §7; modelo base y mejorado del MLP y de la CNN en sus notebooks |
| 4. Validación, métricas y análisis comparativo (20 %) | Informe §9: métricas, matrices de confusión, curvas, análisis de errores y MLP frente a CNN |
| 5. Regularización, mejora y generalización (15 %) | Informe §8 (técnica más efectiva), §9.4 (generalización) y §11 (limitaciones) |
| 6. Informe, presentación y defensa técnica (15 %) | Este informe, la presentación, el prototipo y las 8 preguntas orientadoras, con su respuesta, en la diapositiva 14 |

**Para revisarla.**
1. Crear `.venv-gpu` con `requirements-gpu-windows.txt` y `requirements-newDataset.txt`.
2. Ejecutar `scripts/newDataset/preparar_prototipo.py --muestra 12`: baja los modelos y 12 imágenes de test.
3. Ejecutar `notebooks/Identificar_personaje.ipynb`; con los modelos reales, el notebook completo tomó 2 min 38 s.
4. Los notebooks de entrenamiento ya tienen sus salidas. Para volver a ejecutarlos:
   - descargar el dataset con el comando de «Lo que comparten los modelos»;
   - con `SIMPSONS_PRUEBA=1`, cada notebook corre de punta a punta con 40 imágenes por personaje y 2 épocas;
   - la corrida completa de la CNN toma 16 h 28 min.

**Informe del EFT.** El informe técnico final, que integra las dos redes, la metodología CRISP-DM y el prototipo, está en [docs/Informe_EFT.md](docs/Informe_EFT.md), con su versión de 12 páginas en [PDF](docs/Informe_EFT.pdf). Lo exporta [scripts/exportar_informe.py](scripts/exportar_informe.py) con Edge o Chrome sin interfaz (necesita `markdown-it-py` y `pypdf`).

**Presentación del EFT.** [presentacion_EFT.html](presentacion_EFT.html) tiene 16 diapositivas para la defensa de 10 minutos, ordenadas por las fases de CRISP-DM: rúbrica y entregables, el ciclo, negocio, datos, preparación, modelos, regularización, optimización, evaluación, errores y XAI, generalización y sesgos, el prototipo, las ocho preguntas orientadoras de la pauta con su respuesta, limitaciones y conclusiones. El botón **Presentar** muestra una a la vez (← → para moverse, Esc para salir); `#presentar-5` abre directo en la quinta. La genera [scripts/generar_presentacion_eft.py](scripts/generar_presentacion_eft.py) a partir de la presentación de la EP3, que no cambia.

Las presentaciones son archivos HTML de un solo archivo: descárgalos y ábrelos en el navegador (GitHub solo muestra su código). El botón **Presentar** muestra una diapositiva a la vez en pantalla completa. Las genera [scripts/newDataset/generar_presentacion.py](scripts/newDataset/generar_presentacion.py) desde el resumen JSON y las figuras de cada corrida.

## Metodología: CRISP-DM

El proyecto sigue CRISP-DM (*Cross-Industry Standard Process for Data Mining*): seis fases que se recorren en ciclo y a las que se vuelve cuando una fase posterior muestra algo que cambia una anterior. El pipeline compartido por las dos redes cubre las fases 2 a 5; CRISP-DM agrega el negocio antes y el despliegue después.

<p align="center">
  <img src="docs/figuras/crisp_dm.png" alt="Ciclo CRISP-DM del proyecto: las seis fases, qué se hizo en cada una y la iteración EP1, EP2, EP3 y EFT" width="900">
</p>

| Fase | Qué se hizo | Dónde está |
|---|---|---|
| 1. Comprensión del negocio | Un archivo audiovisual que hay que catalogar: el modelo propone el personaje y una persona valida. Cinco KPIs con umbral fijado antes de entrenar | §2 y §3 de los informes de la EP3 ([CNN](CNN/docs/newDataset/Informe.md), [MLP](PMC/docs/newDataset/Informe.md)) |
| 2. Comprensión de los datos | El dataset de `alfaro96` ampliado: 64 personajes, 56.268 originales, desbalance de 20:1, imágenes de Kaggle y fotogramas de episodio, escenas compartidas | [datos.py](scripts/newDataset/pipeline_comun/datos.py), figura [eda_origen](CNN/docs/newDataset/figuras/eda_origen.png) |
| 3. Preparación de los datos | Renombrado, imágenes alteradas y parecidas, partición 70/20/10 estratificada con semilla 42, redimensionado bilineal a 128 × 128, pesos por clase y, en el MLP, descriptores de color y textura | [generar_imagenes_alteradas.py](scripts/newDataset/generar_imagenes_alteradas.py), [preprocesamiento.py](scripts/newDataset/pipeline_comun/preprocesamiento.py) |
| 4. Modelado | MLP base → GS01 (Grid Search de 36); CNN base → G4 (aumento de datos en línea), con un Random Search en dos etapas. Un factor a la vez, 80 configuraciones en total | Notebooks del [MLP](PMC/notebooks/LosSimpsons_GPU_4060M.ipynb) y de la [CNN](CNN/notebooks/LosSimpsons_GPU_4060M.ipynb), [experimentacion.py](scripts/newDataset/pipeline_comun/experimentacion.py) |
| 5. Evaluación | Test usado una sola vez: matriz de confusión, ROC-AUC, calibración, umbral de revisión, sesgos por subgrupo, Grad-CAM y SHAP, comparación MLP–CNN | [evaluacion.py](scripts/newDataset/pipeline_comun/evaluacion.py), [auditoria.py](scripts/newDataset/pipeline_comun/auditoria.py), matrices de la [CNN](docs/figuras/matriz_confusion_cnn.png) y del [MLP](docs/figuras/matriz_confusion_mlp.png) |
| 6. Despliegue | Modelos finales guardados y publicados (Release y Kaggle Models), prototipo con nivel de confianza, predicción de una imagen, cajas por personaje y dataset en Kaggle | [Identificar_personaje.ipynb](notebooks/Identificar_personaje.ipynb), [predecir_imagen.py](CNN/scripts/newDataset/predecir_imagen.py), [detectar_cajas.py](scripts/newDataset/detectar_cajas.py) |

**El ciclo, recorrido cuatro veces.** EP1 (septiembre): un MLP sobre 25 personajes con la partición de Kaggle, que llegó a 0,517 de accuracy. EP2 (octubre): dataset propio de 64 personajes y primera CNN; la partición propia nació para poder auditar que una misma escena no cayera en entrenamiento y test. EP3 (noviembre): optimización y auditoría de las dos redes con el mismo presupuesto. EFT (diciembre): el umbral de revisión que eligió la auditoría pasa a ser el nivel de confianza del prototipo. Cada notebook tiene una celda «Metodología CRISP-DM» que enlaza cada fase con sus secciones; la figura la dibuja [figura_crisp_dm.py](scripts/newDataset/figura_crisp_dm.py).

## Primero el modelo, después las cajas

El flujo tiene dos pasos separados, y el segundo no interviene en el primero:

1. **Entrenar.** Cada notebook entrena y evalúa su red con la imagen completa: la etiqueta es la carpeta y una predicción acierta si nombra a ese personaje. Ningún notebook usa el script de cajas ni los archivos que deja. Al final, la celda «Selección del modelo final» guarda el modelo con todo lo necesario para usarlo fuera del notebook, en `models_gpu/newDataset/` de cada red:

   | Archivo | Contenido |
   |---|---|
   | `mlp_final.keras` o `cnn_final.keras` | La red entrenada |
   | `<nombre>.json` | Clases, resolución y representación de la entrada |
   | `<nombre>_entrada.py` | Cómo se prepara la entrada. En el MLP son las funciones de descriptores con que se entrenó, copiadas del notebook y comprobadas contra la entrada de test |
   | `<nombre>_particion.csv` | El conjunto (train, val o test) de cada imagen original |

2. **Detectar las cajas.** [scripts/newDataset/detectar_cajas.py](scripts/newDataset/detectar_cajas.py) carga uno de esos modelos y, en cada imagen, pone una caja alrededor de cada personaje y le da un nombre con su confianza, sin anotar nada a mano:
   - **Dónde.** Grounding DINO, un detector preentrenado de Hugging Face, encuentra a cada personaje animado. No sabe quién es cada uno: solo dónde está.
   - **Quién.** El modelo entrenado nombra cada recorte con uno de los 64 personajes y su confianza: si aparece Jasper Beardly, su caja dice `Jasper Beardly · 92 %`.

```mermaid
flowchart LR
    N["Notebook del MLP o de la CNN<br/>entrena con la imagen completa"] --> M["Modelo final<br/>.keras, .json, _entrada.py, _particion.csv"]
    F["Fotograma"] --> G["Grounding DINO<br/>dónde hay un personaje"]
    M --> S["detectar_cajas.py<br/>el modelo nombra cada caja"]
    G --> S
    S --> E["Cada caja con su nombre<br/>Jasper Beardly · 92 %"]
```

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-cajas.txt   # una vez
.\.venv-gpu\Scripts\python.exe scripts\newDataset\detectar_cajas.py --modelo cnn ruta\a\imagen.jpg
.\.venv-gpu\Scripts\python.exe scripts\newDataset\detectar_cajas.py --modelo mlp --dataset --muestra 5
```

El script deja `cajas.csv` (una fila por caja, con el personaje, la confianza y las otras candidatas), cada imagen con sus cajas dibujadas y un `resumen.json` en `cajas_<modelo>/`, junto al modelo. Con `--dataset` toma por defecto solo imágenes de test, que el modelo no vio al entrenar, y deja una hoja de contacto por personaje. Como el modelo aprendió con fotogramas completos, nombra un recorte con menos seguridad que la imagen entera; el resumen informa en cuántas imágenes alguna caja nombra al personaje de la carpeta y en cuántas lo nombra la imagen completa.

## Identificar a un personaje con su nivel de confianza

[notebooks/Identificar_personaje.ipynb](notebooks/Identificar_personaje.ipynb) es el prototipo funcional: recibe una imagen (una ruta, un botón de subida o la carpeta `notebooks/imagenes_prueba/`; si no hay ninguna, toma una original de test al azar) y, sin entrenar nada, muestra:

- el personaje que nombra la CNN final y sus cinco candidatas;
- el **nivel de confianza** frente al umbral de revisión elegido en validación (0,529): *alta* (se acepta sola; en test, el 71,6 % de las imágenes y un 90,4 % de acierto), *media* (va a revisión humana) o *baja* (no es confiable);
- la fiabilidad del personaje predicho en test (precision, recall y F1) y las confusiones conocidas en las que participa;
- Grad-CAM de la primera y la segunda candidata, la estabilidad de la respuesta ante cambios pequeños y la segunda opinión del MLP;
- una ficha PNG y un JSON con el diagnóstico en `notebooks/salidas/`, y una galería para varias imágenes a la vez.

Usa los modelos de `CNN/models_gpu/newDataset/` y `PMC/models_gpu/newDataset/`, y las métricas por personaje y confusiones de test de `resultados/newDataset/GPU/` (`metricas_por_clase_test.csv` y `confusiones_test.csv`, tomadas de las salidas de cada notebook). Sus funciones viven en [scripts/newDataset/pipeline_comun/identificacion.py](scripts/newDataset/pipeline_comun/identificacion.py).

**Los modelos, en cualquier equipo.** `models_gpu/` no se versiona, pero los modelos finales (los cuatro archivos de cada uno) están publicados en el [Release `modelos-v1`](https://github.com/ByFlopp/LosSimpsons_DeepLearning/releases/tag/modelos-v1) y en [Kaggle Models](https://www.kaggle.com/models/diegopyll/los-simpsons-clasificador) (instancias `cnn-g4` y `mlp-gs01`). [scripts/newDataset/preparar_prototipo.py](scripts/newDataset/preparar_prototipo.py) los deja en su carpeta.

**Las imágenes de prueba, sin descargar el dataset.** [data/simpsons_muestra_test/](data/) trae las 12 originales de test que elige la galería con semilla 42, con la estructura `<personaje>/<archivo>`. Si no encuentra el dataset completo, el notebook las usa solo, sin configurar nada. Con `--muestra N`, el script baja otras de Kaggle a esa misma carpeta:

```powershell
.\.venv-gpu\Scripts\python.exe scripts\newDataset\preparar_prototipo.py               # modelos, desde el Release
.\.venv-gpu\Scripts\python.exe scripts\newDataset\preparar_prototipo.py --muestra 24  # más originales de test (CLI de Kaggle)
```

**Evidencia de funcionamiento.** El notebook queda guardado con las salidas de su ejecución del 14-12-2026, con los modelos reales, sin configurar nada y con esas 12 originales de test.
- **La [ficha](docs/figuras/ficha_prototipo.png):** Martin Prince, 85 % de confianza, nivel alto y estable ante todos los cambios pequeños. El Grad-CAM cae sobre su cara, aunque Skinner también está en la escena. El MLP coincide (84 %), pero lo deja en nivel medio, porque su umbral de revisión es 0,958.
- **La [galería](docs/figuras/galeria_prototipo.jpg):** la CNN acierta 7 de 12 y el MLP 3; ocho son fotogramas de episodio, donde la CNN acierta el 67 % en test. Tres errores con confianza alta son confusiones ya medidas en test (Selma → Patty, Chalmers → Skinner y Louie → Fat Tony), y en los tres el personaje que nombra la CNN sí aparece en la imagen.

<p align="center">
  <img src="docs/figuras/ficha_prototipo.png" alt="Ficha del prototipo: Martin Prince, 85 %, nivel de confianza alta, con el Grad-CAM sobre su cara" width="820">
</p>

## Cómo funciona la comparativa

Todo lo que no es el modelo se comparte: los datos, su preparación, el entrenamiento, la elección de la configuración y la evaluación. Cada corrida deja un JSON con las mismas claves en `resultados/newDataset/GPU/rendimiento_gpu_128x128.json`, así que las dos redes se comparan cifra a cifra.

```mermaid
flowchart TD
    A["Dataset: 64 carpetas, una por personaje<br/>56.268 imágenes originales"] --> B["Script compartido<br/>alteradas, parecidas y gemelas"]
    B --> C["Partición estratificada 70 / 20 / 10<br/>semilla 42: 49.148 / 14.130 / 7.067 imágenes"]
    C --> D["Redimensionar la imagen completa<br/>a 128 x 128 px"]
    D --> M["MLP · PMC/<br/>descriptores de color y textura"]
    D --> N["CNN · CNN/<br/>la imagen, sin aplanar"]
    M --> E["Mismo entrenamiento<br/>Adam, batch 128, pesos por clase<br/>y suavizado 0,1"]
    N --> E
    E --> F["Experimentos: un factor a la vez<br/>y búsqueda de hiperparámetros<br/>se elige por F1 macro de validación"]
    F --> G["Una sola prueba en test<br/>criterio de acierto, cinco KPIs<br/>y auditoría de sesgos"]
    G --> H["Un JSON por corrida<br/>comparación MLP frente a CNN"]
    G --> K["Modelo final guardado<br/>lo usa después el script de cajas"]
```

Las cifras de 49.148 / 14.130 / 7.067 imágenes son las de las corridas del 14-11-2026 (CNN) y del 15-11-2026 (MLP); cambian si el dataset crece, por ejemplo con Frinkiac. Las funciones de cada etapa son las mismas para las dos redes y viven en [scripts/newDataset/pipeline_comun/](scripts/newDataset/pipeline_comun/).

## Cómo funciona cada modelo

### MLP: descriptores elegidos a mano

Cada imagen se resume primero en un vector fijo que calcula la CPU: histogramas de color HSV y Lab, en la imagen completa y en sus cuatro cuadrantes, y descriptores de textura LBP, Gabor y HOG. La red solo ve ese vector. Cada neurona se conecta con todas las entradas y no sabe qué parte de la imagen describe cada una, así que el MLP distingue paletas, no formas. En su corrida del 15-11-2026 ganó una entrada de solo color (370 valores), con tres capas ocultas y dropout 0,2, elegida por un Grid Search de 36 configuraciones.

```mermaid
flowchart LR
    A["Imagen completa<br/>tamaño variable"] --> B["Redimensionar<br/>128 x 128 px"]
    B --> C["Color<br/>HSV 170 y Lab 200"]
    B --> T["Textura<br/>LBP 232, Gabor 96 y HOG 1.764"]
    C --> V["Vector de 2.462 descriptores<br/>370 si solo color"]
    T --> V
    V --> S["Estandarizar<br/>media y varianza de train"]
    S --> D1["Densa 512<br/>ReLU, BatchNorm, Dropout 0,3"]
    D1 --> D2["Densa 256<br/>ReLU, BatchNorm, Dropout 0,3"]
    D2 --> O["Softmax<br/>64 probabilidades"]
```

### CNN: filtros que se aprenden

La CNN recibe la imagen completa como un tensor de alto × ancho × 3. Cada bloque aplica filtros de 3 × 3 con los mismos pesos en todas las posiciones, normaliza, activa con ReLU y reduce el mapa a la mitad con *max pooling*. Los primeros bloques responden a bordes y zonas de color; el último, con un campo receptivo de 38 × 38 píxeles, a partes del personaje. El pooling global resume cada uno de los 256 mapas en un número, esté donde esté el patrón, y una capa densa decide entre los 64 personajes.

```mermaid
flowchart TB
    A["Imagen RGB 128 x 128 x 3<br/>sin aplanar"] --> R["Rescaling<br/>de 0-255 a 0-1, dentro del modelo"]
    subgraph EXT["Filtros 3x3 aprendidos"]
        direction LR
        B1["Bloque 1<br/>32 filtros<br/>sale 64 x 64 x 32"] --> B2["Bloque 2<br/>64 filtros<br/>sale 32 x 32 x 64"]
        B2 --> B3["Bloque 3<br/>128 filtros<br/>sale 16 x 16 x 128"]
        B3 --> B4["Bloque 4<br/>256 filtros<br/>sale 8 x 8 x 256"]
    end
    R --> EXT
    EXT --> G["Pooling global promedio<br/>256 valores, uno por filtro"]
    G --> H["Densa 256<br/>ReLU, BatchNorm, Dropout 0,3"]
    H --> O["Softmax<br/>64 probabilidades"]
```

Cada bloque es Conv2D 3 × 3 → BatchNorm → ReLU → MaxPool 2 × 2; la variante E2 usa dos convoluciones por bloque. El modelo base tiene 473.120 parámetros a cualquier resolución: los filtros no cambian con el tamaño de la imagen, solo la cantidad de posiciones que recorren.

### Lo que cambia entre los dos

| | MLP | CNN |
|---|---|---|
| Entrada | Vector de 2.462 descriptores de la imagen (370 en el modelo final) | Tensor de la imagen, sin aplanar |
| Estructura espacial | Se pierde: cada neurona ve todo el vector | Se conserva: cada filtro mira una vecindad de 3 × 3 |
| Características | Fijas, elegidas a mano | Aprendidas junto con el resto de la red |
| Dónde se calcula la entrada | En la CPU, antes de la red | Dentro de la red, en la GPU |
| Parámetros del modelo final | 1.059.648 (GS01) | 473.120 (G4) |
| Explicación de la decisión | SHAP agrupado por canal de color y zona de la imagen | Grad-CAM sobre la imagen |

## Cómo se entrena y se elige cada modelo

Los dos modelos pasan por el mismo protocolo, con un bucle de entrenamiento propio sobre PyTorch: Adam con tasa `1e-3`, batch 128, pesos por clase (la raíz cuadrada de los balanceados), suavizado de etiquetas 0,1, parada temprana y `ReduceLROnPlateau`. Todas las configuraciones tienen el mismo presupuesto: hasta 60 épocas, con paciencia 12. Cada variante cambia un solo factor respecto del modelo base: la entrada, la profundidad, la activación, la tasa de aprendizaje, el batch, el dropout, Batch Normalization, L2, el aumento de datos, los pesos por clase o el suavizado. Después, una búsqueda de hiperparámetros explora cómo interactúan: Random Search en dos etapas en la CNN y Grid Search en el MLP, cuya época es 23 veces más barata.

```mermaid
flowchart TD
    A["Modelo base<br/>hasta 60 épocas, paciencia 12"] --> B["Variantes de un solo factor<br/>el mismo presupuesto"]
    B --> C{"¿Cuántos factores superan a la base<br/>en F1 macro de validación?"}
    C -->|dos o más| D["C1 combina los cambios ganadores"]
    C -->|uno o ninguno| E["No se entrena C1"]
    D --> R["Búsqueda de hiperparámetros<br/>Random Search (CNN) o Grid Search (MLP)"]
    E --> R
    R --> F["Modelo final<br/>mayor F1 macro de validación"]
    F --> G["Prueba única en test<br/>métricas, KPIs, auditoría y Grad-CAM o SHAP"]
```

El test no se toca hasta el final. Una predicción es correcta si nombra al personaje de la carpeta. La accuracy por escena, que además acepta a otro personaje presente (misma escena del episodio o imagen gemela en otra carpeta), se informa solo como referencia.

## Resultados: MLP frente a CNN

Corridas en GPU (NVIDIA GeForce RTX 4060 Laptop) a 128 × 128, con la imagen completa y el criterio de la carpeta. Cada corrida nueva reemplaza el JSON de `resultados/newDataset/GPU/` de cada modelo; las anteriores quedan en el historial de Git.

| Modelo | Corrida | Configuración final | Parámetros | Accuracy | Top-3 | F1 macro | Segundos por época | Duración |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MLP | 15-11-2026 | GS01 - Grid Search | 1.059.648 | 0,556 | 0,732 | 0,557 | 2,25 | 2 h 02 min |
| CNN | 14-11-2026 | G4 - aumento de datos en línea | 473.120 | **0,775** | **0,908** | **0,755** | 51,7 | 16 h 28 min |

Los cinco KPIs tienen umbrales fijados antes de entrenar:

| KPI | Métrica en test | Umbral | MLP | CNN |
|---|---|---:|---:|---:|
| Cobertura de asistencia | Top-3 accuracy | ≥ 0,70 | 0,732 | 0,908 |
| Equidad entre personajes | F1 macro | ≥ 0,45 | 0,557 | 0,755 |
| Automatización sin revisión | Accuracy | ≥ 0,50 | 0,556 | 0,775 |
| Ventaja sobre lo trivial | Accuracy / clase mayoritaria | ≥ 4× | 9,4× | 13,2× |
| Costo de catalogación | Imágenes por segundo, de extremo a extremo | ≥ 1.000 | 1.360 (con los descriptores en la CPU) | 3.567 |

**Lo que muestra la comparación**

- **La CNN gana:** 22,0 puntos más de accuracy y 19,8 de F1 macro, con el mismo proceso y los mismos datos. Lo que decide es la representación: dentro de la CNN, la mejor variante (el aumento de datos en línea) sube el F1 macro de validación 3,8 puntos, y dentro del MLP, pasar a solo color sube 6,9.
- **Los dos cumplen los cinco KPIs**, pero el MLP por poco: con un umbral elegido en validación para un 90 % de acierto, resuelve sin revisión solo el 14,3 % del test, frente al 71,6 % de la CNN.
- **La forma separa lo que el color confunde.** Homero, Marge, Bart y Lisa comparten la piel amarilla, y el MLP, que solo ve sus histogramas de color, los confunde entre sí: acierta 11,3 puntos menos en la familia que en el resto. La CNN los sube a un F1 de 0,78 a 0,82, y la auditoría no encuentra sesgo para la familia Simpson.
- **El costo se mueve al entrenamiento.** Una época de la CNN cuesta 23 veces lo que una del MLP, y la corrida completa de la EP3 tomó 16 h 28 min. A cambio, la CNN usa la GPU de verdad (el 99,4 % del tiempo, frente al 27,8 % del MLP) y no calcula descriptores en la CPU antes de clasificar: cataloga 2,6 veces más rápido de extremo a extremo.
- **La auditoría encuentra lo que la accuracy esconde.** La CNN acierta el 93 % de las imágenes de Kaggle y el 67 % de los fotogramas de episodio; es subconfiada, y con un umbral elegido en validación resuelve sola el 71,6 % del test con un 90,4 % de acierto. Casi todos sus errores confiados nombran a otro personaje que sí está en la imagen.

Las lecturas completas están en el [README del MLP](PMC/README.md), el [README de la CNN](CNN/README.md), sus informes y las dos presentaciones.

## Lo que comparten los modelos

**Dataset.** 64 personajes y 56.268 imágenes originales, una carpeta por personaje, sin partición previa. La etiqueta de cada imagen es siempre el nombre de su carpeta.

Está publicado en Kaggle: **[diegopyll/los-simpsons-dataset](https://www.kaggle.com/datasets/diegopyll/los-simpsons-dataset)** (6,6 GB). Viene ya preparado, así que los notebooks lo usan tal cual. Trae:
- las variantes alteradas y parecidas;
- los registros `_renombres.csv`, `_alteraciones.csv`, `_parecidas.csv` y `_gemelas.csv`.

En el repositorio no se versiona: por defecto se busca en `~/Desktop/simpsons_dataset`, o en la ruta de la variable de entorno `SIMPSONS_DATASET`. Para descargarlo hace falta la CLI de Kaggle: se instala con `pipx install kaggle` y se inicia sesión con `kaggle auth login`.

```powershell
kaggle datasets download diegopyll/los-simpsons-dataset -p $HOME\Desktop\simpsons_dataset --unzip
```

**Preparación del dataset.** Cada original se llama `<personaje>_<número>` (`homer_simpson_2294.jpg`). [scripts/newDataset/renombrar_imagenes.py](scripts/newDataset/renombrar_imagenes.py) deja así las que lleguen con otro nombre (por ejemplo, desde Frinkiac): sin `--aplicar` muestra cómo quedarían; con `--aplicar` borra las variantes anteriores, renombra y guarda el nombre anterior en `_renombres.csv`. Después, [scripts/newDataset/generar_imagenes_alteradas.py](scripts/newDataset/generar_imagenes_alteradas.py) genera dentro del dataset las variantes alteradas y las versiones filtradas de las imágenes casi idénticas, con el nombre de su original, y registra las imágenes repetidas entre carpetas de personajes distintos. Nunca modifica las originales y se detiene si alguna no tiene el formato. Se ejecutan desde la raíz del repositorio cada vez que cambia el dataset:

```powershell
.\.venv-gpu\Scripts\python.exe scripts\newDataset\renombrar_imagenes.py --aplicar
.\.venv-gpu\Scripts\python.exe scripts\newDataset\generar_imagenes_alteradas.py
```

Con eso los notebooks ya se pueden ejecutar: no necesitan nada más del dataset. Las cajas alrededor de cada personaje van después del entrenamiento (ver «Primero el modelo, después las cajas»).

Los pasos completos, con sus opciones y la versión en Docker, están en la [guía del dataset nuevo](PMC/notebooks/README.md).

**Ampliación con Frinkiac.** 52 personajes tienen menos de 1000 imágenes originales. `pnpm frinkiac` los completa hasta 1000 con fotogramas de Frinkiac, ubicados con los guiones de Kaggle:
- guarda todo en `frinkiac_ampliacion/`, junto al dataset en el Escritorio;
- deja cada personaje en `por_revisar/` para la revisión manual;
- con `pnpm frinkiac clasificar`, la CNN separa esas imágenes en seguras, dudosas y ruido, y solo se revisan a mano las dudosas;
- al terminar abre un issue en este repositorio.

También puede correr en una EC2 con S3. Solo agrega originales: las variantes sintéticas se generan después, con el script anterior. Los detalles están en [scripts/newDataset/frinkiac/](scripts/newDataset/frinkiac/README.md).

**Entorno.** Keras 3 sobre PyTorch, en Windows nativo (`.venv-gpu`) o en Docker:

| Archivo | Para qué |
|---|---|
| `requirements-gpu-windows.txt` | Entorno `.venv-gpu`: Keras 3 sobre PyTorch con CUDA. Los pasos de instalación están en `PMC/notebooks/oldDataset/README_GPU.md`, en el historial de Git (commit `4b8b80e`). |
| `requirements-newDataset.txt` | scikit-image, para los descriptores de color y textura del MLP del dataset nuevo. |
| `requirements-cajas.txt` | transformers, para el detector de `scripts/newDataset/detectar_cajas.py`, que se usa después de entrenar. Se instala en `.venv-gpu`; los notebooks no lo necesitan. |
| `Dockerfile` y `docker-compose.yml` | Jupyter Lab con la GPU y el dataset montados: copia `.env.example` como `.env`, pon la ruta del dataset y ejecuta `docker compose up --build`. |

## Estructura del repositorio

```text
.
├── PMC/                            # Perceptrón multicapa: todo su trabajo, con su propio README
│   ├── notebooks/                  # Notebook de GPU a 128 × 128 del dataset nuevo
│   ├── models_gpu/newDataset/      # Modelo final y sus archivos (y cajas_<modelo>/), ignorados por Git
│   ├── resultados/<oldDataset|newDataset>/GPU/
│   ├── scripts/                    # Lanzadores de los notebooks de GPU
│   ├── images/                     # Imágenes de los notebooks y del README del MLP
│   ├── docs/                       # Informes de la EP1 y la EP3 (con sus figuras), pauta de la EP1 y material
│   ├── presentacion_resultados_PMC.html  # Presentación de resultados del MLP (23 diapositivas)
│   └── README.md
├── CNN/                            # Red convolucional: mismo dataset y mismo proceso, con su propio README
│   ├── notebooks/                  # Notebook de GPU a 128 × 128 del dataset nuevo
│   ├── models_gpu/newDataset/      # Modelo final y sus archivos (y cajas_<modelo>/), ignorados por Git
│   ├── resultados/newDataset/GPU/  # JSON de la corrida a 128 × 128
│   ├── scripts/                    # Lanzador del notebook de GPU y predicción de imágenes
│   ├── images/                     # Imágenes de los notebooks
│   ├── docs/                       # Encargo de la EP3 e informe técnico, con sus figuras
│   ├── presentacion_resultados_CNN.html  # Presentación de resultados de la CNN (23 diapositivas)
│   └── README.md
├── notebooks/
│   ├── Identificar_personaje.ipynb # Prototipo: una imagen -> personaje, nivel de confianza, Grad-CAM y ficha
│   ├── imagenes_prueba/            # Imágenes propias para el prototipo (ignoradas por Git)
│   └── salidas/                    # Fichas y diagnósticos generados (ignorados por Git)
├── data/simpsons_muestra_test/     # 12 originales de test para el prototipo; el dataset completo está en Kaggle
├── docs/
│   ├── Informe_EFT.md              # Informe técnico del EFT (y su PDF de 12 páginas)
│   ├── EFT_TLY1102_Instrucciones y Pauta_Presentación_Estudiante.pdf  # Pauta y rúbrica del EFT
│   └── figuras/                    # Figuras del EFT: ciclo CRISP-DM, matrices de confusión, ejemplos y ficha del prototipo
├── scripts/exportar_informe.py     # Exporta el informe a PDF A4 con Edge o Chrome sin interfaz
├── scripts/generar_presentacion_eft.py  # Genera presentacion_EFT.html desde la presentación de la EP3
├── presentacion_EFT.html           # Presentación de la defensa del EFT (16 diapositivas, modo Presentar)
├── presententacion_resultados_ep3.html  # Presentación de la EP3 (historial)
├── scripts/newDataset/
│   ├── pipeline_comun/             # Funciones del pipeline, comunes al MLP y a la CNN
│   ├── preparar_prototipo.py       # Baja los modelos finales (Release) y una muestra de test (Kaggle)
│   ├── extraer_figuras.py          # Copia a docs/figuras/ figuras de las salidas guardadas de los notebooks
│   ├── figura_crisp_dm.py          # Dibuja docs/figuras/crisp_dm.png
│   ├── generar_presentacion.py     # Genera la presentación de cada red desde su corrida (presentacion/)
│   ├── renombrar_imagenes.py       # Deja cada original como <personaje>_<número> (antes de generar)
│   ├── generar_imagenes_alteradas.py  # Prepara el dataset nuevo: alteradas, parecidas y gemelas
│   ├── detectar_cajas.py           # Después de entrenar: cada personaje en su caja, con su nombre y su confianza
│   ├── tests/                      # Pruebas del módulo común, del script de cajas y de la recreación
│   └── frinkiac/                   # pnpm frinkiac: amplía con Frinkiac a 1000 originales por personaje
├── images/logoLosSimpsons.png
├── Dockerfile
├── docker-compose.yml
├── .env.example                    # Ruta del dataset para Docker; se copia como .env
├── requirements-gpu-windows.txt
├── requirements-newDataset.txt
├── requirements-cajas.txt          # transformers, para detectar_cajas.py (después de entrenar)
├── package.json                    # Atajos de pnpm (pnpm frinkiac)
└── README.md                       # Este documento
```

Cada modelo sigue la misma organización: una carpeta propia con `notebooks/`, `models_gpu/`, `resultados/` y `scripts/`.

## Integrantes

- Diego Ignacio Peña y Lillo Luhrs
- Vincent Farenden Cerón
- Rodrigo Ignacio Martínez Becker
- Iván Manuel Pavón Barría

Trabajo para la asignatura **Técnicas Avanzadas para Machine Learning_001D**.
