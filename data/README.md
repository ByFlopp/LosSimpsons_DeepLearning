# Datos

## `simpsons_muestra_test/`: 12 imágenes de prueba, incluidas

Son las 12 originales de **test** que elige la galería del prototipo con semilla 42, con la misma estructura que el
dataset (`<personaje>/<archivo>`). Ningún modelo las vio al entrenar ni al elegir hiperparámetros. Si no encuentra el
dataset completo, `notebooks/Identificar_personaje.ipynb` las usa solo, sin configurar nada: compara cada predicción
con la carpeta y avisa a qué conjunto fue cada original.

`scripts/newDataset/preparar_prototipo.py --muestra N` baja de Kaggle otras originales de test a esta misma carpeta.

## El dataset completo: en Kaggle (6,6 GB)

Los notebooks de entrenamiento (`CNN/` y `PMC/notebooks/`) usan el dataset completo, publicado en
[diegopyll/los-simpsons-dataset](https://www.kaggle.com/datasets/diegopyll/los-simpsons-dataset): 64 personajes,
56.268 originales y las variantes alteradas y parecidas ya generadas. Pesa demasiado para el repositorio. Con la CLI de
Kaggle (`pipx install kaggle` y `kaggle auth login`):

```powershell
kaggle datasets download diegopyll/los-simpsons-dataset -p $HOME\Desktop\simpsons_dataset --unzip
```

Los notebooks lo buscan en `~/Desktop/simpsons_dataset`, o en la ruta de la variable de entorno `SIMPSONS_DATASET`.
Con `SIMPSONS_PRUEBA=1` corren de punta a punta en versión corta, con 40 imágenes por personaje y 2 épocas.

Las imágenes son de la serie Los Simpson (© Disney / 20th Television) y se usan solo con fines académicos.
