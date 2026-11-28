# Instalación y consumo desde CLion, RStudio, Python y Colab

Esta distribución se apoya en el núcleo `vMAR` C23 ya consolidado.
Mantener ambas carpetas al mismo nivel:

```text
vMAR_Proyecto/
  vMAR/
  vMAR.MLP/
```

## En CLion (C23)

Abrir `vMAR.MLP` y ejecutar en su terminal:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DVMAR_MLP_BUILD_SHARED=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

`vMAR.MLP` enlaza la biblioteca matemática `vMAR`, **sin reconstruir sus
algoritmos como nuevas funciones MLP**. Los oráculos R–C23 son opcionales
para la compilación habitual, pero obligatorios cuando se afirma paridad.

## En RStudio

Instalar primero el paquete R `vMAR.Core`. El código R real de `vMAR.MLP`
está en `R-package/` (versión 0.1.3):

```r
devtools::install("/ruta/vMAR.Core", upgrade = FALSE)
devtools::install("/ruta/vMAR.MLP/R-package", upgrade = FALSE)
setwd("/ruta/vMAR.MLP/R-package")
devtools::load_all()
devtools::document()
devtools::test()
devtools::check()
```

`upgrade` requiere un valor lógico (`FALSE`), no la cadena `"never"`.
Antes de publicar el paquete R, actualizar el correo de ejemplo incluido
en `DESCRIPTION` por el correo autorizado del responsable.

## En Python y Google Colab

Para acceder a todas las familias públicas de la distribución MLP
(redes, gradientes, entrenamiento, memoria/control, decisiones y ventanas
temporales), compilar la biblioteca compartida con
`-DVMAR_MLP_BUILD_SHARED=ON`, instalar `python/` y establecer
`VMAR_MLP_LIBRARY` con la ruta real de `.dylib` (Mac) o `.so` (Linux).

El consumidor Python no utiliza una implementación paralela de las
ecuaciones; llama a C23. Las instrucciones completas para Colab, desde
dos ZIP sin publicación de GitHub, están en [INSTALLATION_EN.md](INSTALLATION_EN.md).

Ejemplo:

```python
from vmar_mlp import NativeLibrary, Network

native = NativeLibrary()
with Network(native, (2, 6, 2), ("tanh", "identity")) as model:
    print(model.predict([1., 0.]))
```
