# vMAR.MLP — Biblioteca neuronal diferencial en C23

**Distribución para revisión de GitHub:** integra la biblioteca C23,
el paquete original R `vMAR.MLP` 0.1.3 (`R-package/`) y el nuevo consumidor
Python nativo (`python/`), dependiente del núcleo `vMAR` ya distribuido.

**Guías:** [CLion, RStudio, Python y Colab](docs/INSTALACION_ES.md) ·
[API pública C23–R–Python](docs/PUBLIC_API_MATRIX.md) ·
[revisión de publicación](docs/PUBLICATION_REVIEW.md) ·
[cierre documental y comparación de fuentes](docs/FINAL_RELEASE_REVIEW_ES.md) ·
[English README](README.md).

Versiones: C23 `0.1.2`; R `0.1.3`; Python experimental `0.1.2a1`.
Antes de subir a GitHub, comparar esta fuente C23 con el proyecto CLion
más reciente para no perder cambios posteriores.

**Autor:** Rubén Alexander More Valencia. Proyecto **DSNeuralRNAS**.

`vMAR.MLP` construye redes multicapa configurables sobre el núcleo matemático independiente `vMAR`, sin duplicar sus integradores ni sustituir los mecanismos consolidados de memoria, control y trazabilidad.

## Funcionalidad

- Redes multicapa con activaciones configurables y parámetros observables.
- Predicción, pérdida y gradientes analíticos.
- Aprendizaje diferencial mediante Euler y RK4 del núcleo `vMAR`.
- Memoria neuronal, control y trayectorias observables de entrenamiento.
- Evaluación de acciones y valores, con selección determinista.
- Construcción de ventanas temporales multicanal con retraso y horizonte configurables.

La ley matemática general del aprendizaje es \(d\theta/dt=-\eta\nabla L(\theta)\). El tiempo del fenómeno, el tiempo de optimización y la memoria neuronal son componentes diferentes.

## Organización e instalación

Los encabezados públicos se encuentran en `include/vmar_mlp/`. Los contratos ejecutables están en `tests/`, los generadores de referencia R en `reference/` y el consumidor externo en `examples/external_consumer/`.

Sitúa `vMAR` y `vMAR.MLP` como carpetas hermanas:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Para generar y activar pruebas opcionales R–C23, consulta los scripts de `reference/`; la ausencia de un archivo de referencia no significa que esa comparación haya pasado.

## Consumo desde otros lenguajes

**C23:** utiliza los contratos de los archivos `.h` y el destino CMake instalado `vmar::mlp`. Hay un ejemplo independiente en `examples/external_consumer/`.

**R:** utiliza los paquetes de referencia `vMAR.Core` y `vMAR.MLP` en RStudio. Esta carpeta contiene el código C23, **no** una copia reconstruida del paquete R, que debe incorporarse desde su fuente oficial actual.

**Python:** la distribución opcional [vMAR.MLP.RL](../vMAR.MLP.RL/README.es.md) incluye un consumidor Python que llama al motor neuronal C23 para predicción, gradientes y entrenamiento diferencial, además de aprendizaje por refuerzo.

## Procedencia y limitaciones

Esta carpeta se preparó con el código disponible en `vMAR_Proyecto.zip` y la recuperación G1.1-R. El CMake del material declara versión `0.1.2`, mientras que la versión R validada por el investigador es `0.1.3`. **Antes de subirla a GitHub, compara esta carpeta con la copia C23 más reciente de CLion** y conserva las mejoras que únicamente existan allí.

Los resultados experimentales y la correspondencia numérica no demuestran superioridad universal de ningún mecanismo.

Licencia MIT. © 2026 Rubén Alexander More Valencia. Consulta `CITATION.cff` y `NEWS.md`.
