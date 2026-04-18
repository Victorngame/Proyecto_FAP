# Experimentos de Memorización en Modelos de Difusión

Este repositorio contiene dos notebooks para replicar y analizar los experimentos principales del artículo **_On the Edge of Memorization in Diffusion Models_**. Los códigos evalúan cómo cambia el comportamiento de un modelo al aumentar su capacidad, con énfasis en la transición entre **generalización** y **memorización**.

## Contenido

- `gmm_shared_gmm_varying_model_size.ipynb`  
  Replica el experimento base con **mezclas gaussianas isotrópicas**.

- `colored_imagenet_shared_gmm_varying_model_size.ipynb`  
  Replica el experimento con **datos estructurados tipo imagen coloreada**, inspirado en el experimento *colored* del paper.

## Objetivo general

El propósito de estos notebooks es estudiar empíricamente cómo el aumento del número de componentes del modelo afecta:

- la pérdida de entrenamiento,
- la pérdida de validación,
- la distancia entre muestras generadas y datos de entrenamiento,
- la distancia entre muestras generadas y la distribución verdadera,
- la varianza aprendida,
- y la razón de memorización (*memorization ratio*).

Con esto se busca observar si el modelo:

1. **generaliza**, es decir, aprende la estructura subyacente de los datos, o
2. **memoriza**, es decir, reproduce ejemplos específicos del conjunto de entrenamiento.

---

## 1. Descripción de cada notebook

### 1.1 `gmm_shared_gmm_varying_model_size.ipynb`
Este notebook implementa un experimento sobre datos sintéticos generados a partir de una **mezcla gaussiana isotrópica**.

### Qué hace
- Instala dependencias.
- Clona el repositorio `diffusion_mem_gen`.
- Carga el `orchestrate.py` correspondiente al experimento GMM.
- Genera datos sintéticos con una distribución gaussiana de referencia.
- Entrena modelos con distintos números de componentes.
- Compara los resultados con referencias teóricas como:
  - *Ground Truth*
  - *Memorizing*
  - *Partial Memorization*
- Agrega métricas y genera gráficas.

### Parámetros relevantes detectados
- `dim = 100` → dimensión del espacio de datos.
- `gt_num_components = 4` → número de componentes de la distribución verdadera.
- `gt_means_scale = sqrt(dim)` → escala de las medias verdaderas.
- `gt_var_scale = 1.0` → varianza de la distribución verdadera.
- `num_samples_train = 100`
- `num_samples_val = 100`
- `num_samples_eval = 50`
- `num_components_to_train = [10, 50, 100]`
- `num_components_to_evaluate = [10, 50, 100]`
- `num_epochs_train = 10`
- `peak_lr = 1e-3`
- `init_strategy = IsoHomGMMInitStrategy.PMEM`

### Qué se espera observar
A medida que el número de componentes del modelo aumenta, la pérdida de entrenamiento disminuye. Sin embargo, cuando la capacidad del modelo es demasiado alta, puede aparecer memorización, evidenciada por:

- pérdida de entrenamiento muy baja,
- pérdida de validación alta,
- distancia casi cero a muestras de entrenamiento,
- y colapso de la varianza aprendida.

---

### 1.2 `colored_imagenet_shared_gmm_varying_model_size.ipynb`
Este notebook implementa una versión más compleja del experimento, usando datos con estructura tipo imagen.

### Qué hace
- Instala dependencias.
- Clona el repositorio `diffusion_mem_gen`.
- Localiza el `orchestrate.py` asociado al experimento *colored/fashion*.
- Genera datos a partir de plantillas visuales coloreadas.
- Entrena modelos con distinto número de plantillas/componentes.
- Evalúa el comportamiento del modelo conforme crece su capacidad.
- Agrega métricas y genera gráficas.

### Parámetros relevantes detectados
- `img_shape = (15, 15)` → tamaño de la imagen base.
- `flatten_img = False` → se conserva la estructura espacial.
- `gt_num_templates = 6` → número de plantillas verdaderas.
- `gt_color_dim = 3` → dimensión del color (por ejemplo RGB).
- `gt_color_var_scale = 1.0`
- `num_samples_train = 100`
- `num_samples_val = 100`
- `num_samples_eval = 50`
- `num_samples_viz = 9`
- `num_epochs_train = 200`
- `peak_lr = 1e-4`
- `init_strategy = ColoredSignalTemplateInitStrategy.PMEM`
- `init_template_sparsity = 0.15`
- `init_color_var_scale = 1e-6`
- `num_templates_to_train = range(10, 100+1, 10)`
- `num_templates_to_evaluate = range(2, 100+1, 2)`

### Qué se espera observar
Este experimento busca verificar si el fenómeno de memorización sigue apareciendo en datos con mayor estructura. En general, se espera que:

- con poca capacidad el modelo no ajuste bien,
- con capacidad intermedia generalice mejor,
- y con capacidad alta memorice las imágenes del entrenamiento.

---

## 2. Requisitos

Los notebooks instalan automáticamente las dependencias necesarias, entre ellas:

- `jax[cpu]`
- `equinox`
- `optax`
- `diffusionlab`
- `wandb`
- `datasets`
- `huggingface-hub`
- `pyyaml`
- `matplotlib`
- `pandas`

Además, ambos notebooks clonan e instalan en modo editable el repositorio:

- `https://github.com/DruvPai/diffusion_mem_gen`

---

## 3. Flujo general de ejecución

En ambos notebooks el flujo sigue la misma lógica:

1. **Instalación de librerías y clonado del repositorio base**.
2. **Configuración del entorno** y desactivación de W&B en modo online.
3. **Carga del módulo `orchestrate.py` correcto** según el experimento.
4. **Definición de la configuración principal**.
5. **Generación de datos**.
6. **Creación de configuraciones de entrenamiento y baselines**.
7. **Entrenamiento de modelos** con diferentes tamaños.
8. **Evaluación de métricas**.
9. **Agregación y visualización de resultados**.

---

## 4. Métricas principales

Los notebooks producen gráficas y métricas para analizar la transición entre generalización y memorización.

### Pérdidas
- **Train Loss**: error sobre datos de entrenamiento.
- **Validation Loss**: error sobre datos no vistos.

### Distancias
- **Distance to nearest sample**: mide qué tan cerca están las muestras generadas de los datos de entrenamiento.
- **Distance to nearest true mean**: mide qué tan cerca están de la distribución verdadera.
- **Distance to second nearest sample**: ayuda a verificar si una muestra coincide con un dato específico o con una región general.

### Parámetros del modelo
- **Learned variance**: permite detectar colapso de varianza.
- **Learned means near samples**: indica si las medias aprendidas se alinean con datos individuales.
- **Learned means near true means**: indica si el modelo aprende la estructura real.

### Memorización
- **Memorization ratio**: fracción de muestras generadas que pueden considerarse memorizadas según el criterio del experimento.

---

## 5. Interpretación esperada de resultados

### Señales de generalización
- Train loss y validation loss bajas.
- Distancia razonable a muestras de entrenamiento.
- Menor distancia a medias verdaderas.
- Varianza estable.

### Señales de memorización
- Train loss casi cero.
- Validation loss alta.
- Distancia al vecino más cercano casi cero.
- Distancia alta al segundo vecino.
- Varianza aprendida colapsada.
- Memorization ratio cercano a 1.

---

## 6. Salidas esperadas

Los experimentos generan:

- directorios de resultados con marca de tiempo,
- archivos de configuración,
- métricas agregadas,
- y gráficas como:
  - `avg_train_loss.png`
  - `avg_val_loss.png`
  - `trained_avg_dist_to_sample.png`
  - `trained_avg_dist_to_true_mean.png`
  - `trained_learned_mean_near_sample.png`
  - `trained_learned_mean_near_true_mean.png`
  - `trained_memorization_ratio.png`
  - `trained_variance.png`

---

## 7. Notas importantes

- Los notebooks están preparados para ejecutarse en entornos tipo **Google Colab**.
- En ambos casos se desactiva W&B online con:
  - `os.environ["WANDB_MODE"] = "disabled"`
- El notebook colored tiene lógica adicional para asegurarse de cargar el `orchestrate.py` correcto y no mezclarlo con el experimento GMM.
- Los nombres de los experimentos incluyen timestamp para separar ejecuciones.

---

## 8. Referencia académica

Estos códigos fueron utilizados para reproducir y estudiar experimentalmente ideas del artículo:

Buchanan, S., Pai, D., Ma, Y., & De Bortoli, V. (2025). *On the edge of memorization in diffusion models*. arXiv.

---

## 9. Uso sugerido

Se recomienda ejecutar primero:

1. `gmm_shared_gmm_varying_model_size.ipynb`
2. `colored_imagenet_shared_gmm_varying_model_size.ipynb`

De esta forma, primero se entiende el caso base de mezcla gaussiana simple y después se analiza el caso estructurado tipo imagen.

---

## 10. Autoría del README

Este README fue redactado para documentar el propósito, flujo, configuración y métricas de los notebooks utilizados en la réplica experimental del proyecto.
