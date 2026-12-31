<p align="center"><a href="https://damiantorresmx11.github.io/quetzalli/"><img src="docs/images/quetzal.jpg" width="520" alt="Un quetzal en una rama con musgo, con trazado de rayos en el navegador"></a></p>

# Quetzalli

**Convierte un modelo 3D en un solo archivo HTML con trazado de rayos.** Mándalo por correo, llévalo en
una USB o súbelo a cualquier hosting. Abre en el navegador, sin conexión y con luz real: sin visor que
instalar, sin servidor y sin CDN.

```bash
npx github:damiantorresmx11/quetzalli pack modelo.glb        # crea modelo.html
```

O sin terminal: **[suelta tu .glb en esta página](https://damiantorresmx11.github.io/quetzalli/)**. El modelo no sale de tu computadora.

*La imagen de arriba es una captura de uno de esos archivos: 1.7 millones de triángulos y el motor, 14.5 MB en total.*
*Quetzalli* significa «pluma preciosa» en náhuatl. [Read in English](README.md).

## Por qué

Los visores en tiempo real simulan la luz con mapas precalculados y trucos de pantalla. Los trazadores de
rayos la calculan, pero piden una instalación, una GPU grande o un proyecto de desarrollo alrededor.
Quetzalli mete el trazador *dentro del archivo que compartes*, y la página suele pesar menos que el modelo:

| Modelo | Triángulos | .glb | .html, motor incluido |
|---|--:|--:|--:|
| [Coche de juguete](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar), 6 texturas | 108,936 | 5.4 MB | **3.3 MB** |
| Escena de materiales, 3 texturas | 109,646 | 10.9 MB | **0.8 MB** |
| Quetzal, color por vértice | 1,713,756 | 107.4 MB | **14.5 MB** |
| [Botella](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/WaterBottle), casi todo es textura | 4,510 | 9.0 MB | 9.3 MB, o 0.8 MB con texturas WebP |

La página convierte las texturas a WebP; la línea de comandos no las toca. En geometría pura, el tamaño es
parecido al de Draco: mejor en el quetzal (14.0 contra 14.6 MB) y peor en el coche (2.9 contra 2.1 MB).

## Qué incluye

| | |
|---|---|
| ![](docs/images/materials.jpg) | ![](docs/images/night.jpg) |
| ![](docs/images/car.jpg) | ![](docs/images/page.jpg) |

- **Materiales reales**: metal, vidrio rugoso con absorción, barniz, iridiscencia de película delgada, terciopelo, hojas translúcidas, recortes alfa, partes luminosas y mapas de normales.
- **Cuatro luces**: estudio, día, noche y bosque, que se cambian dentro del archivo.
- **Corre en lo que la gente tiene**: mide la máquina y ajusta resolución y carga. Se desarrolló en un procesador sin GPU, donde es lento pero funciona.
- **Girar, acercar y guardar una imagen**, con mouse, táctil o teclado. En español e inglés.
- **Una imagen en vez de un error** si el navegador no tiene WebGPU, en los archivos hechos con la página.

## Velocidad

Medido en Chrome a 1280 × 720, hasta siete rebotes, en una RTX 4060 de escritorio:

| Modelo | De abrir el archivo a la primera imagen | Muestras por segundo | Escena en memoria de GPU |
|---|--:|--:|--:|
| Coche | 2 s | 71 | 6 MB |
| Materiales | 1.5 s | 52 | 6 MB |
| Quetzal | 5.6 s | 84 | 87 MB |

La imagen sirve desde las primeras muestras, porque el filtro de ruido actúa desde la primera, y queda
limpia con unos cientos. Sin GPU, en dos núcleos de servidor, el coche tardó 5 s por muestra a 640 × 480:
suficiente para una imagen fija, no para girar con fluidez. Ahí el visor baja la resolución solo.

## Opciones

Las mismas que en el [README en inglés](README.md#options), o `quetzalli --help`. La página exporta la vista, la luz y el título que ves en pantalla.

## Límites

- Necesita WebGPU: Chrome, Edge y Safari actuales, y Firefox donde esté activado.
- Las texturas KTX2 todavía no funcionan. Draco y meshopt sí.
- Todavía no hay animación; los modelos con huesos aparecen en su pose de reposo.
- La escena debe caber en los límites de GPU del navegador, en la práctica unos cuantos millones de triángulos.
- La página contiene tu modelo. Alguien decidido puede extraerlo, como en cualquier visor web.

## Quetzalli Studio

El repositorio incluye también [Studio](studio/README.md), el motor fuera de línea del que nació el
proyecto: un trazador CUDA en Python con volúmenes, piel, dispersión y desenfoque de movimiento, comparado
contra Mitsuba 3.

MIT, hecho por [DMLABS](https://dmlabs.mx). Cómo contribuir: [CONTRIBUTING.md](CONTRIBUTING.md). Avisos de terceros: [THIRD_PARTY.md](THIRD_PARTY.md).
