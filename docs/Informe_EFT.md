# Informe técnico — Identificar personajes de Los Simpson con redes neuronales: del modelo al prototipo

**Evaluación Final Transversal (EFT)** · TLY1102 Técnicas Avanzadas de Machine Learning, sección 001D · Profesor
Francisco Javier Jerez Salazar · 14-12-2026

**Integrantes:** Diego Ignacio Peña y Lillo Luhrs · Vincent Farenden Cerón · Rodrigo Ignacio Martínez Becker · Iván
Manuel Pavón Barría

**Repositorio:** [github.com/ByFlopp/LosSimpsons_DeepLearning](https://github.com/ByFlopp/LosSimpsons_DeepLearning)
· **Dataset:** [kaggle.com/datasets/diegopyll/los-simpsons-dataset](https://www.kaggle.com/datasets/diegopyll/los-simpsons-dataset)
· **Modelos:** [Release `modelos-v1`](https://github.com/ByFlopp/LosSimpsons_DeepLearning/releases/tag/modelos-v1) y
[Kaggle Models](https://www.kaggle.com/models/diegopyll/los-simpsons-clasificador)

## Resumen ejecutivo

| Tema | Lo importante |
|---|---|
| Problema | Un archivo audiovisual crece más rápido de lo que un equipo puede catalogarlo. El sistema propone qué personaje aparece en cada imagen y una persona valida |
| Solución | Una red convolucional (CNN) de cuatro bloques y 473.120 parámetros que identifica a 64 personajes y dice qué tan confiable es su respuesta. Un perceptrón multicapa (MLP) entrenado con el mismo proceso sirve de modelo base |
| Resultado en test | CNN: accuracy 0,775, F1 macro 0,755, top-3 0,908 y ROC-AUC 0,987. MLP: 0,556, 0,557, 0,732 y 0,940. Las dos cumplen los cinco KPIs |
| Valor para el negocio | Con el umbral elegido en validación (0,529), la CNN cataloga sola el 71,6 % de las imágenes con un 90,4 % de acierto; el resto va a revisión con tres sugerencias |
| Técnica más efectiva | El aumento de datos en línea: +3,8 puntos de F1 macro de validación y una brecha entre entrenamiento y validación que baja de 0,142 a 0,033 |
| Límite principal | Acierta el 93 % de las imágenes de Kaggle y el 67 % de los fotogramas de episodio; confunde a personajes casi iguales (Patty y Selma, Rod y Todd) |
| Prototipo | `notebooks/Identificar_personaje.ipynb`: una imagen → personaje, nivel de confianza, Grad-CAM, estabilidad, segunda opinión del MLP y una ficha |

## 1. Descripción del problema de negocio · *Fase 1 de CRISP-DM: comprensión del negocio*

Un archivo audiovisual (un canal, una productora o un servicio de streaming) acumula miles de fotogramas y
recortes de una serie. Para buscarlos, licenciarlos o medir la presencia de cada personaje hay que etiquetarlos, y
etiquetar a mano no escala. El problema técnico es una **clasificación multiclase de etiqueta única**: dada una
imagen RGB de Los Simpson, decir cuál de 64 personajes aparece, con su confianza.

La decisión de diseño que ordena todo el proyecto es que **el modelo propone y una persona valida**: el trabajo pasa
de *etiquetar* a *revisar*. Por eso no basta con una accuracy alta: el sistema tiene que saber cuándo su respuesta se
puede aceptar sola y cuándo debe mandarla a revisión, y tiene que ser justo con los personajes secundarios, que son
la mayoría del catálogo. No es el encargo de un cliente real, así que el valor se expresa en KPIs medibles sobre los
datos (§3).

**Propósito y alcance.** El sistema asiste la catalogación: clasifica la imagen completa en uno de 64 personajes de
la serie (etiqueta única, conjunto cerrado) y dice cuánto confiar en la respuesta. Quedan fuera las fotos de personas
reales, los personajes que no están entre los 64 —el modelo siempre responde uno, por eso el nivel de confianza— y
nombrar a varios personajes de una misma imagen, que se deja a `scripts/newDataset/detectar_cajas.py`.

## 2. Objetivos del proyecto

**General.** Desarrollar, optimizar y comparar dos redes neuronales —un MLP de base y una CNN— que identifiquen al
personaje de una imagen entre 64, y llevar la mejor a un prototipo que entregue la predicción con un nivel de
confianza útil para catalogar.

**Específicos.** (1) Preparar un dataset propio y auditable, con una partición que impida filtrar información del
test. (2) Entrenar ambas redes con el mismo pipeline y el mismo presupuesto. (3) Medir el aporte de cada técnica de
regularización y optimizar hiperparámetros. (4) Evaluar con métricas adecuadas al desbalance, matriz de confusión,
ROC-AUC, calibración, sesgos y explicabilidad. (5) Elegir la arquitectura con evidencia y desplegarla en un
prototipo funcional.

## 3. Definición de KPIs

Los umbrales se fijaron **antes de entrenar** y son los mismos para las dos redes.

| KPI | Qué mide en el negocio | Métrica en test | Umbral | MLP | CNN |
|---|---|---|---:|---:|---:|
| Cobertura de asistencia | Si la respuesta está entre tres sugerencias | Top-3 accuracy | ≥ 0,70 | 0,732 | **0,908** |
| Equidad entre personajes | Que el catálogo sirva para todos | F1 macro | ≥ 0,45 | 0,557 | **0,755** |
| Automatización sin revisión | Imágenes que el sistema resuelve solo | Accuracy | ≥ 0,50 | 0,556 | **0,775** |
| Ventaja sobre lo trivial | Información real frente a etiquetar todo como Homero | Accuracy / clase mayoritaria | ≥ 4× | 9,4× | **13,2×** |
| Costo de catalogación | Procesar el archivo en un tiempo razonable | Imágenes por segundo, de extremo a extremo | ≥ 1.000 | 1.360 | **3.567** |

Las dos redes cumplen los cinco, pero el MLP apenas: con su propio umbral de revisión solo cataloga sin ayuda el
14,3 % del test, frente al 71,6 % de la CNN (§9.4).

## 4. Descripción de las fuentes de datos y variante propia · *Fase 2: comprensión de los datos*

La fuente es el dataset *Los Simpson* de Kaggle (`alfaro96`), uno de los cuatro de la pauta: 42 personajes y unas
20.000 imágenes. **Por qué este y no los otros tres:** es el que el equipo trabaja desde la EP1, así que permite cerrar
un ciclo completo de CRISP-DM; tiene un caso de negocio concreto, catalogar un archivo; y sus personajes, dibujados con
el mismo trazo y una paleta compartida, ponen a prueba justo la diferencia entre combinar colores (MLP) y aprender la
forma (CNN). El equipo lo amplió con fotogramas de episodio obtenidos de Frinkiac y ubicados con los guiones de Kaggle, hasta **64 personajes y
56.268 imágenes originales**: 22.162 de Kaggle (retratos donde el personaje llena el encuadre) y 34.106 fotogramas de
episodio (planos generales, a menudo con varios personajes). La versión preparada está publicada en Kaggle
(`diegopyll/los-simpsons-dataset`, 6,6 GB). La etiqueta de cada imagen es siempre el nombre de su carpeta.

**Variante del grupo**, frente a las opciones que ofrece la pauta:

| Opción de la pauta | Cómo la aplica el proyecto |
|---|---|
| Selección de clases | Los 64 personajes, con todas sus imágenes y sin tope: aparecen los secundarios y los que se parecen entre sí |
| Semilla propia | Semilla 42 en la partición, los pesos iniciales y las búsquedas |
| Imágenes con mayor dificultad | Una variante alterada (giro de 10 a 20°, cambio de color y filtro de textura) por cada cuarto de las originales, y los fotogramas de episodio |
| Clases visualmente parecidas | La familia Simpson (comparte la piel amarilla), Patty y Selma, Rod y Todd, Lenny y Carl: se auditan aparte |
| Estrategias de preprocesamiento distintas | El MLP recibe descriptores de color y textura; la CNN, la imagen. Se probó también la entrada en escala de grises (R1) |
| Clasificación reducida o reducción del dataset | No se aplican: un catálogo real necesita a todos los personajes, así que el dataset se amplió en vez de reducirse |

**Clases seleccionadas (64):** Abraham Simpson, Agnes Skinner, Apu Nahasapeemapetilon, Barney Gumble, Bart Simpson, Capitán McCallister, Carl Carlson, Charles Montgomery Burns, Jefe Wiggum, Cletus Spuckler, Comic Book Guy, Disco Stu, Dolph Starbeam, Dr. Hibbert, Dr. Nick Riviera, Edna Krabappel, Fat Tony, Gary Chalmers, Gil, Willie, Helen Lovejoy, Herb Powell, Homero Simpson, Jasper Beardly, Jimbo Jones, Juez Snyder, Kang y Kodos, Kearney Zzyzwicz, Kent Brockman, Kirk Van Houten, Krusty, Lenny Leonard, Lionel Hutz, Lisa Simpson, Lou, Louie, Maggie Simpson, Manjula, Marge Simpson, Martin Prince, Maude Flanders, Alcalde Quimby, Milhouse Van Houten, Miss Hoover, Moe Szyslak, Mona Simpson, Ned Flanders, Nelson Muntz, Otto Mann, Patty Bouvier, Director Skinner, Profesor Frink, Rainier Wolfcastle, Ralph Wiggum, Reverendo Lovejoy, Rico Texano, Rod Flanders, Selma Bouvier, Sideshow Bob, Sideshow Mel, Snake, Todd Flanders, Troy McClure y Waylon Smithers.

Respecto de la EP1 (25 personajes y la partición de Kaggle) el dataset cambió por tres razones: un catálogo real
incluye a los secundarios, una CNN aprende sus filtros de los píxeles y necesita más ejemplos, y una partición propia
permite auditar que la misma escena no caiga en entrenamiento y en test.

## 5. Preparación y análisis exploratorio de los datos (EDA) · *Fases 2 y 3*

| Hallazgo | Evidencia | Decisión |
|---|---|---|
| Desbalance | De 3.118 imágenes (Homero) a 151 (Maggie): 20,6:1 | Pesos por clase, partición estratificada, selección por F1 macro |
| Dos orígenes | 60,6 % fotogramas de episodio y 39,4 % Kaggle, en la misma proporción en los tres conjuntos | Auditoría por origen |
| Tamaños dispares | De 28 a 2.700 px de ancho y de 42 a 3.600 de alto; mediana 960 × 720 | Imagen completa a 128 × 128 |
| Casi duplicados | 9.040 originales casi idénticas a otra del mismo personaje | Se usa una versión filtrada |
| Escenas compartidas | 23,8 % con otro personaje presente; parejas frecuentes: Lou y Wiggum, Patty y Selma, Chalmers y Skinner | Accuracy por escena como referencia; se anticipan las confusiones |

<p align="center"><img src="../CNN/docs/newDataset/figuras/eda_origen.png" width="50%" alt="Imágenes originales por personaje y por fuente"></p>

*Figura 1. Originales por personaje y fuente. Los personajes principales vienen sobre todo de Kaggle; los
secundarios, casi solo de fotogramas de episodio, que son más difíciles: el origen será el sesgo principal (§9.3).*

**Transformaciones**, cada una con una comprobación automática en el notebook:

1. **Partición antes que los píxeles.** Cada personaje se reparte 70/20/10, estratificado y con semilla 42, antes de
   leer una sola imagen; cada alterada y cada parecida va al conjunto de su original. Ninguna imagen ni sus variantes
   aparece en dos conjuntos, y la desviación máxima de la estratificación es de 0,35 %.
2. **Redimensionado.** RGB y 128 × 128 con interpolación bilineal, sin recortar. La CNN recibe el tensor
   `(N, 128, 128, 3)` en `uint8` (3,2 GB en la VRAM) y escala a [0, 1] dentro del modelo.
3. **Descriptores del MLP.** Histogramas HSV (170) y Lab (200) de la imagen y sus cuadrantes, LBP (232), Gabor (96) y
   HOG (1.764): 2.462 valores, estandarizados solo con entrenamiento.
4. **Etiquetas y pesos.** One-hot de 64 posiciones; peso por clase igual a la raíz del balanceado (0,55 para Homero,
   2,48 para Maggie), calculado solo con entrenamiento.

| Conjunto | Originales | Alteradas | Total |
|---|---:|---:|---:|
| Entrenamiento (70 %) | 39.387 | 9.761 | 49.148 |
| Validación (20 %) | 11.254 | 2.876 | 14.130 |
| Test (10 %) | 5.627 | 1.440 | 7.067 |

## 6. Metodología utilizada (CRISP-DM)

El proyecto sigue CRISP-DM: seis fases que se recorren en ciclo y a las que se vuelve cuando una fase posterior
muestra algo que cambia una anterior. El pipeline común de las dos redes (`scripts/newDataset/pipeline_comun/`, un
módulo por etapa) cubre las fases 2 a 5; el negocio va antes y el despliegue después. Cada sección de este informe
lleva su fase, y cada notebook tiene una celda «Metodología CRISP-DM» que la enlaza con sus secciones.

![Ciclo CRISP-DM del proyecto](figuras/crisp_dm.png)

*Figura 2. Qué se hizo en cada fase, dónde está en el repositorio y las cuatro vueltas del ciclo.*

El ciclo se recorrió cuatro veces. **EP1:** un MLP sobre 25 personajes llegó a 0,517 de accuracy. **EP2:** dataset
propio de 64 personajes y primera CNN; de la evaluación se volvió a la preparación para tener una partición
auditable. **EP3:** optimización y auditoría de las dos redes con el mismo presupuesto. **EFT:** la auditoría pasa al
despliegue; su umbral de revisión es el nivel de confianza del prototipo.

## 7. Desarrollo de los modelos de aprendizaje automático · *Fase 4: modelado*

Las dos redes comparten todo salvo el modelo: la partición, los pesos por clase y un bucle de entrenamiento propio en
PyTorch con los datos en la VRAM (Keras 3 define el modelo). Se entrenan con Adam (tasa 10⁻³), batch 128, entropía
cruzada con suavizado de etiquetas de 0,1, un máximo de 60 épocas, parada temprana con paciencia 12 que restaura la
mejor época y `ReduceLROnPlateau` (×0,5 tras 4 épocas sin mejora).

| | MLP base | MLP mejorado (GS01) | CNN base | CNN mejorada (G4) |
|---|---|---|---|---|
| Entrada | 2.462 descriptores | 370 de color | Imagen 128 × 128 × 3 | Igual |
| Arquitectura | Densas 512 y 256, BatchNorm, dropout 0,3 | Densas 1024, 512 y 256, dropout 0,2 | 4 bloques Conv 3 × 3 (32-64-128-256) + BatchNorm + MaxPool; pooling global; densa 256 con dropout 0,3 | Igual a la base |
| Cambio que la mejora | — | Solo color, una capa más, menos dropout | — | Aumento de datos en línea en la GPU: espejo, giro ≤ 10°, escala 0,9-1,1, desplazamiento ≤ 8 %, brillo y contraste |
| Parámetros | 1.411.904 | 1.059.648 | 473.120 | 473.120 |
| F1 macro de validación | 0,458 | **0,563** (+10,5) | 0,714 | **0,752** (+3,8) |
| Brecha entrenamiento-validación | 0,397 | 0,337 | 0,142 | **0,033** |

La CNN conserva la estructura espacial: cada filtro mira una vecindad de 3 × 3 y el último bloque cubre 38 × 38 px.
Un MLP sobre los píxeles necesitaría 25,2 millones de pesos solo en su primera capa; por eso recibe descriptores.

## 8. Optimización de hiperparámetros y aplicación de las técnicas seleccionadas · *Fase 4*

**Regularización.** Cada técnica se midió frente al modelo base cambiando solo ese factor y con el mismo presupuesto
(Δ = variación del F1 macro de validación, en puntos):

| Técnica | CNN | MLP | Lectura |
|---|---:|---:|---|
| Quitar el dropout | −5,7 (brecha 0,31) | −7,5 | Imprescindible: sin él la red memoriza |
| Dropout 0,5 en vez de 0,3 | −0,2 | +0,2 | Más dropout no ayuda |
| Quitar Batch Normalization | −2,5 | −1,1 | Aporte claro, sobre todo en la CNN |
| L2 | −0,1 | −0,7 | Sin efecto con Adam |
| Quitar las alteradas (aumento fuera de línea) | +0,1 | −2,6 | Útil para el MLP |
| Quitar el suavizado de etiquetas | −1,1 | −3,5 | Útil en ambas |
| **Aumento de datos en línea** | **+3,8 (brecha 0,033)** | no aplica | **La técnica más efectiva** |

**¿Qué técnica fue más efectiva?** El aumento de datos en línea en la CNN: es la única que mejora la validación y
además casi elimina la brecha. La lección es la misma en las dos redes: ayuda lo que **cambia lo que la red ve**
(aumento, alteradas, suavizado, la entrada de solo color en el MLP), no lo que restringe más los pesos (L2, más
dropout). En el MLP no se aplica, porque recalcular los descriptores en la CPU en cada época costaría unos dos minutos
por época.

**Búsqueda de hiperparámetros.** Primero un factor a la vez, para atribuir cada diferencia a una causa; después una
búsqueda que mide las interacciones. La CNN usó un **Random Search en dos etapas** sobre tasa, dropout, L2 y aumento
(72 combinaciones; 8 al azar con 15 épocas y las 2 mejores con el presupuesto completo: 3 h 11 min, frente a ~60 h
de una grilla). Llegó a la misma conclusión: RS1, con aumento, empata con G4 (0,751); RS2, sin él, queda bajo la base.
El MLP, 23 veces más barato por época, usó un **Grid Search completo** de 36 configuraciones (76 min): el dropout
decide (F1 medio de 0,556 con 0,2 frente a 0,493 con 0,5) y corrige a la combinación de un factor, que había
heredado un dropout 0,5 útil solo con la entrada anterior. En total se entrenaron **80 configuraciones** (26 de la
CNN y 54 del MLP), siempre elegidas por F1 macro de **validación**.

![Comparación de las configuraciones de la CNN](../CNN/docs/newDataset/figuras/experimentos.png)

*Figura 3. CNN: accuracy y F1 macro de validación de cada configuración de un factor (izquierda) y su pérdida de
validación por época (derecha). G4, con aumento en línea, queda primera y con la menor pérdida; la tasa de 10⁻⁴, tanh
y la escala de grises, últimas.*

![Curvas de aprendizaje del modelo base de la CNN](../CNN/docs/newDataset/figuras/curvas_modelo_base.png)

*Figura 4. CNN base: se detiene en la época 42 con su mejor pérdida de validación en la 30 (0,877 de accuracy en
entrenamiento y 0,736 en validación, brecha de 0,142). La parada temprana restaura la época 30; G4 baja la brecha a
0,033.*

## 9. Evaluación de resultados mediante métricas apropiadas · *Fase 5*

El test se abrió **una sola vez**, con el modelo elegido en validación. Por eso la comparación entre modelo base y
mejorado se hace en validación (§7) y la de MLP frente a CNN, en test.

### 9.1 Métricas

| Métrica en test | MLP (GS01) | CNN (G4) | Diferencia |
|---|---:|---:|---:|
| Accuracy | 0,556 | **0,775** | +22,0 puntos |
| F1 macro / ponderado | 0,557 / 0,554 | **0,755 / 0,776** | +19,8 / +22,2 |
| Top-3 accuracy | 0,732 | **0,908** | +17,7 |
| ROC-AUC macro | 0,940 | **0,987** | +4,7 |
| Accuracy por escena (referencia) | 0,648 | 0,848 | +20,0 |
| ECE (calibración) | **0,044** | 0,078 | El MLP calibra mejor |
| Errores con confianza > 0,80 | 401 | **137** | |

La CNN supera 49,6 veces al azar (1/64) y 13,2 veces a la clase mayoritaria. Su F1 macro de test (0,755) es
prácticamente el de validación (0,752): elegir entre muchas configuraciones no infló la cifra. Por personaje, 53 de 64
tienen F1 ≥ 0,60 y ninguno queda bajo 0,30; los mejores son Kang y Kodos (0,96) y Krusty (0,94), y los peores, Rod
Flanders (0,32) y Helen Lovejoy (0,39). La correlación entre imágenes de entrenamiento y F1 es de solo 0,25: el
desbalance pesa menos que el parecido.

<p align="center">
  <img src="figuras/matriz_confusion_mlp.png" width="49%" alt="Matriz de confusión del MLP">
  <img src="figuras/matriz_confusion_cnn.png" width="49%" alt="Matriz de confusión de la CNN">
</p>

*Figura 5. Matrices de confusión normalizadas por fila, en test: MLP (izquierda) y CNN (derecha). La diagonal de la
CNN es más nítida; sus manchas fuera de ella son pares de personajes parecidos o que salen juntos.*

![Curvas ROC de los cinco mejores y los cinco peores personajes](../CNN/docs/newDataset/figuras/auditoria.png)

*Figura 6. ROC uno contra el resto de la CNN. Incluso los peores personajes superan 0,91 de AUC: Rod Flanders tiene
0,947 de AUC y 0,32 de F1, porque el modelo lo ordena bien pero Todd, que se le parece, queda por delante.*

### 9.2 Análisis de errores

La CNN se equivoca en 1.589 imágenes (22,5 %). Las confusiones más frecuentes son de personajes **dibujados casi
iguales** —Selma como Patty en el 42,2 % de sus imágenes, Todd como Rod en el 30,0 %, Lenny como Carl en el 20,7 %— o
que **salen juntos** —Louie como Fat Tony (22,4 %), Wiggum como Lou (19,8 %), Burns como Smithers (11,9 %)—. Ninguna
de las quince más frecuentes es de la familia Simpson. La confianza separa aciertos (0,78 de media) de errores
(0,42), y en los diez errores más confiados el personaje predicho sí aparece en la imagen: el 32,3 % de los errores
nombra a otro personaje de la escena. Hay también **ruido de etiquetas**: imágenes cuya carpeta no corresponde al
personaje que muestran (Agnes Skinner en la carpeta de Helen Lovejoy).

<p align="center"><img src="figuras/errores_cnn.png" width="74%" alt="Errores de la CNN cometidos con mayor confianza"></p>

*Figura 7. Los diez errores más confiados de la CNN: todos nombran a otro personaje presente en la escena.*

### 9.3 Sesgos y explicabilidad

![Desempeño de la CNN por subgrupo](../CNN/docs/newDataset/figuras/auditoria_3.png)

*Figura 8. Accuracy y F1 macro de la CNN por subgrupo de test.*

El sesgo grande es el **origen**: 0,933 de accuracy en imágenes de Kaggle frente a 0,670 en fotogramas de episodio
(26,3 puntos). El tamaño de la clase pesa poco (6,8 puntos entre tercios) y la familia Simpson ya no es un problema
(0,779 frente a 0,774), cuando en el MLP acertaba 11,3 puntos menos que el resto: el MLP solo ve histogramas de color
y la piel amarilla es común a los cuatro; la CNN separa por forma.

<p align="center">
  <img src="../CNN/docs/newDataset/figuras/mapa_activacion_cada_clase.jpg" width="38%" alt="Grad-CAM de un ejemplo por personaje">
  <img src="../PMC/docs/newDataset/figuras/shap_mlp.png" width="38%" alt="SHAP del MLP por canal de color y zona">
</p>

*Figura 9. Grad-CAM de la CNN, un ejemplo por personaje (izquierda), y SHAP del MLP por canal de color y zona
(derecha).*

**Grad-CAM** muestra que la CNN mira al personaje, sobre todo a la cara: el 10 % de píxeles más cálidos reúne el
72,7 % de la influencia, y la concentración se correlaciona con el recall del personaje (0,52). **SHAP** explica el
MLP solo en términos de canales y zonas: el tono (canal H y eje b\*) reúne el 44 % de la explicación. Para quien
cataloga, la explicación de la CNN es más útil: está sobre la misma imagen.

### 9.4 Calibración, umbral de revisión y generalización

La CNN es **subconfiada** (ECE 0,078; confianza media 0,698 frente a 0,775 de accuracy), el lado seguro del error
para catalogar. El **umbral de revisión** se eligió en validación para que lo aceptado acierte al menos el 90 %:
0,529. En test, las imágenes que lo superan son el **71,6 %** y la CNN acierta el **90,4 %** de ellas (en validación,
71,8 % y 90,0 %). El MLP necesita 0,958 y solo cubre el 14,3 %.

<p align="center"><img src="../CNN/docs/newDataset/figuras/auditoria_2.png" width="82%" alt="Calibración de la CNN"></p>

*Figura 10. Calibración de la CNN en test: la curva queda sobre la diagonal (subconfiada) y los errores se concentran
en las confianzas bajas. Por eso un umbral separa bien lo que se acepta solo de lo que va a revisión.*

| Evidencia de generalización | MLP | CNN |
|---|---:|---:|
| Brecha entrenamiento-validación del modelo final | 0,337 | **0,033** |
| Caída en imágenes alteradas frente a originales (puntos) | 9,0 | **1,2** |
| Errores con confianza > 0,80 por cada 1.000 imágenes | 56,7 | **19,4** |
| F1 macro de validación → test | 0,563 → 0,557 | 0,752 → 0,755 |

**Arquitectura seleccionada: la CNN G4.** Gana en desempeño, generalización, explicabilidad, automatización y
velocidad de catalogación de extremo a extremo (2,6 veces más rápida, porque no calcula descriptores en la CPU), con
menos de la mitad de parámetros. El MLP gana solo en costo de entrenamiento (2,25 s por época frente a 51,7) y en
calibración. El costo se paga una vez; la calidad se aprovecha en cada imagen.

## 10. Prototipo y evidencia de funcionamiento · *Fase 6: despliegue*

`notebooks/Identificar_personaje.ipynb` recibe una imagen (una ruta, un botón de subida, una carpeta o una original
de test al azar) y, sin entrenar nada, la prepara igual que en el entrenamiento y entrega:

- el personaje y las cinco candidatas de la CNN;
- un **nivel de confianza**: *alta* si supera el umbral de 0,529 (se acepta sola), *media* entre 0,25 y el umbral (va
  a revisión humana, avisando si la segunda candidata está cerca) y *baja* bajo 0,25 (probablemente fuera de lo que
  conoce, porque el modelo siempre responde uno de los 64);
- la fiabilidad del personaje predicho en test y las confusiones conocidas en las que participa;
- Grad-CAM de las dos primeras candidatas, la estabilidad ante cambios pequeños (espejo, recorte, brillo, giro) y la
  segunda opinión del MLP;
- una **ficha** PNG y un JSON en `notebooks/salidas/`, y una galería para varias imágenes.

En otro equipo, `preparar_prototipo.py` (en `scripts/newDataset/`) descarga los modelos del Release `modelos-v1`
(también están en Kaggle Models) y, si se pide, las originales de test que elegiría la galería, sin bajar los 6,6 GB
del dataset.

![Ficha del prototipo](figuras/ficha_prototipo.png)

*Figura 11. Ficha generada el 14-12-2026 con los modelos reales sobre la original de test que elige la semilla 42:
Martin Prince al 85 %, nivel alto, margen de 81,7 puntos y estable en todas las variantes. El Grad-CAM se concentra en
su cara (0,91), aunque Skinner también está en la escena. El MLP coincide (84 %), pero en nivel medio: su umbral es 0,958.*

En la galería de 12 originales de test que elige el notebook con semilla 42, la CNN acierta 7 y el MLP 3; ocho son
fotogramas de episodio. Tres de los errores con nivel alto son confusiones ya medidas (Selma → Patty, Chalmers →
Skinner, Louie → Fat Tony), y en los tres el personaje nombrado sí está en la imagen. Una muestra aleatoria de 24
imágenes en el notebook de la CNN da 19 aciertos. Son muestras pequeñas: la cifra de referencia es la del test
completo.

<p align="center"><img src="figuras/galeria_prototipo.jpg" width="62%" alt="Galería del prototipo con 12 imágenes de test"></p>

*Figura 12. Galería del prototipo: verde = se acepta sola, ámbar = revisión humana.*

## 11. Conclusiones, limitaciones y recomendaciones para el negocio

**Conclusiones.** (1) La representación decide: con el mismo pipeline, aprender filtros de la imagen (CNN) supera en
22 puntos a combinar descriptores elegidos a mano (MLP), y separa a los personajes que el color confunde. (2) La
regularización que sirve es la que da variedad a los datos: el aumento en línea fue la mejora clara. (3) Comparar con
el mismo presupuesto cambia la lectura: con 35 épocas, la ventaja del aumento en línea era la mitad. (4) La auditoría
encuentra lo que la accuracy esconde: el sesgo de origen, la subconfianza y un umbral que permite catalogar tres de
cada cuatro imágenes al 90 % de acierto.

| Limitación | Medida propuesta |
|---|---|
| Fotogramas de episodio: 0,67 frente a 0,93 en Kaggle | Más fotogramas de planos generales; informar siempre la cifra por origen |
| Personajes casi iguales o que salen juntos | Nombrar a cada personaje en su caja (`detectar_cajas.py`) o una salida multietiqueta |
| Ruido de etiquetas | Revisar los errores muy confiados y los muy dudosos, y limpiar sus carpetas |
| Conjunto cerrado: siempre responde uno de los 64 | Nivel de confianza baja y revisión humana |
| G4 seguía mejorando en la época 60 | Más épocas para las configuraciones con aumento |
| Variación entre corridas de hasta 1,9 puntos | Varias semillas o validación cruzada |
| Tomas casi idénticas entre conjuntos (+6,1 puntos) | Partición por episodio o por grupo de tomas |

**Recomendaciones para el negocio.** Desplegar la CNN como **asistente**, no como catalogador autónomo: aceptar sola
la respuesta sobre 0,529 (unas tres de cada cuatro imágenes) y mostrar las tres sugerencias en el resto (la correcta
está ahí el 90,8 % de las veces). Planificar la revisión según el origen: en un archivo de episodios, esperar cerca de
un 67 % de acierto. No usar el catálogo para medir presencia en pantalla sin limpiar antes las etiquetas: contaría a
Patty y a Lou 1,41 veces sus apariciones. No usarlo con fotos de personas reales y restringirlo a fines académicos:
personajes y fotogramas son obras protegidas.

**Con más tiempo o recursos:** *transfer learning* (EfficientNet, ResNet) en lugar de entrenar desde cero; más épocas
y un aumento más fuerte; calibración por temperatura; AdamW, que desacopla el *weight decay*; mayor resolución con
precisión mixta (dos variantes no cupieron en 8 GB de VRAM); y un detector por personaje integrado al prototipo.

## 12. Reproducibilidad, criterios de autenticidad y estructura de carpetas

| Criterio de autenticidad | En este proyecto | Dónde |
|---|---|---|
| Semilla | 42, en la partición, la inicialización de los pesos y las búsquedas | §5, notebooks |
| Clases seleccionadas | Los 64 personajes de §4; la etiqueta es siempre la carpeta | §4, `*_final.json` |
| Partición | 70/20/10 estratificada por personaje, antes de leer los píxeles; cada variante con su original | §5, `*_final_particion.csv` |
| Transformaciones | RGB a 128 × 128 bilineal; escalado a [0, 1] dentro de la CNN; 370 descriptores de color estandarizados en el MLP; one-hot; pesos por clase | §5, `*_final_entrada.py` |
| Arquitectura | CNN G4: 4 bloques Conv 3 × 3 (32-64-128-256), pooling global y densa 256. MLP GS01: densas 1024-512-256 | §7 |
| Hiperparámetros | Adam 10⁻³, batch 128, suavizado 0,1, dropout 0,3 (CNN) y 0,2 (MLP), hasta 60 épocas, paciencia 12, tasa ×0,5 tras 4 épocas | §7, §8 |

Keras 3.15.1 sobre PyTorch 2.14.0 (CUDA 13.0), Python 3.13, Windows 11 y una RTX 4060 Laptop de 8 GB, en local
(acordado con el profesor). La corrida completa de la CNN tomó 16 h 28 min y la del MLP 2 h 02 min; con
`SIMPSONS_PRUEBA=1` cada notebook corre de punta a punta en versión corta (40 imágenes por personaje y 2 épocas).
Cada cifra sale de las salidas guardadas o del resumen JSON; el código común tiene 125 pruebas automáticas.

```text
README.md                                          # guía de la entrega y de la ejecución
data/      -> dataset de Kaggle en ~/Desktop/simpsons_dataset (o SIMPSONS_DATASET)
CNN/ y PMC/notebooks/LosSimpsons_GPU_4060M.ipynb   # entrenamiento y evaluación, con salidas (fases 1-5)
CNN/ y PMC/models_gpu/newDataset/                  # modelos finales (Release modelos-v1 o Kaggle Models)
CNN/ y PMC/resultados/ · CNN/ y PMC/images/        # resúmenes JSON y métricas · imágenes de los notebooks
notebooks/Identificar_personaje.ipynb              # prototipo (fase 6)
scripts/newDataset/pipeline_comun/                 # funciones del pipeline, comunes a las dos redes
docs/                                              # este informe, la pauta y las figuras del EFT
```

Para ejecutar sin modificaciones: crear `.venv-gpu` con `requirements-gpu-windows.txt` y
`requirements-newDataset.txt`; descargar el dataset (`kaggle datasets download diegopyll/los-simpsons-dataset -p
~/Desktop/simpsons_dataset --unzip`, ya trae las variantes); bajar los modelos con
`scripts/newDataset/preparar_prototipo.py`; y abrir los notebooks con el kernel de `.venv-gpu`.

<div class="salto"></div>

## Anexo A. Trazabilidad: decisiones, pruebas y cambios

| Fecha | Decisión, prueba o cambio | Evidencia |
|---|---|---|
| 09-09-2026 | Inicio: MLP sobre 25 personajes con la partición de Kaggle (EP1) | commits `2ca9582` a `7951810` |
| 15-09-2026 | Entrenamiento en GPU en Windows nativo con Keras 3 sobre PyTorch | `6e38f8b` |
| 15-10-2026 | Dataset propio de 64 personajes; imágenes alteradas y parecidas | `84cb9a5`, `ea85e71` |
| 19-10-2026 | Se agrega la CNN; corrida a tres resoluciones: 0,797 con 40.123 originales | `6db8274`, `df30303` |
| 06/09-11-2026 | Ampliación con Frinkiac; corrida del MLP del 09-11 (C1, accuracy 0,544) | `87aa0f4`, `4b8b80e` |
| 13-11-2026 | Corrida de la CNN: G4 gana con 35 épocas para las variantes (0,747) | `5d8f50e` |
| 15-11-2026 | Renombrado `<personaje>_<número>`: 56.268 originales (408 menos) | `69f6ab1` |
| 14/15-11-2026 | Mismo presupuesto (60 épocas, paciencia 12) para todas; Random Search, auditoría: CNN 0,775 | `e46e411` |
| 15-11-2026 | Grid Search de 36: MLP GS01, 0,556; medición de costo corregida (mediana de 3, tras calentar) | `73469e9` |
| 15-11-2026 | Dataset publicado en Kaggle | `437aaa8` |
| 13-12-2026 | Prototipo de identificación con nivel de confianza | `b6eaca8` |
| 14-12-2026 | Prototipo ejecutado con los modelos reales; modelos publicados; figuras y CRISP-DM | `9c20c34`, `d8043d0`, `17c9ce4` |

**Corridas comparadas.** CNN 13-11 → 14-11: con el presupuesto completo la ventaja de G4 sobre la base se duplicó (de
1,9 a 3,8 puntos) y el test subió de 0,747 a 0,775; los errores confiados subieron de 104 a 137. MLP 09-11 → 15-11:
el Grid Search cambió el dropout de 0,5 a 0,2 (test de 0,544 a 0,556) y la ROC-AUC se midió por primera vez (0,940).
Frente a octubre (0,797), la CNN baja a 0,775 porque el test tiene más fotogramas (60 % frente a 44,7 %): con la
proporción de octubre daría unos 0,816. Las versiones anteriores de cada JSON quedan en el historial de Git.

## Referencias

- Alfaro, A. (s. f.). *Los Simpson* [conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/alfaro96/los-simpson
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
- Bergstra, J. y Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR, 13*, 281-305.
- Guo, C., Pleiss, G., Sun, Y. y Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Ioffe, S. y Szegedy, C. (2015). Batch Normalization. *ICML*.
- Srivastava, N. et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR, 15*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks. *ICCV*.
- Lundberg, S. M. y Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Shorten, C. y Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big
  Data, 6*, 60.
