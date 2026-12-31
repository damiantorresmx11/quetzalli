<p align="center"><a href="https://damiantorresmx11.github.io/quetzalli/"><img src="docs/images/quetzal.jpg" width="520" alt="A quetzal on a mossy branch, path traced in a browser"></a></p>

# Quetzalli

**Turn a 3D model into one HTML file that path traces it.** Send it by mail, put it on a USB stick, drop
it on any host. It opens in a browser, offline, with real light: no viewer to install, no server, no CDN.

```bash
npx github:damiantorresmx11/quetzalli pack model.glb        # writes model.html
```

Or without a terminal: **[drop your .glb on this page](https://damiantorresmx11.github.io/quetzalli/)**. The model never leaves your computer.

*The picture above is a screenshot of such a file: 1.7 million triangles and the renderer, 14.5 MB in total.*
*Quetzalli* is Nahuatl for "precious feather". [Leer en español](README.es.md).

## Why

Real-time viewers fake light with baked maps and screen tricks. Path tracers compute it, but expect an
installation, a big GPU or a development project around them. Quetzalli puts a path tracer *inside the
file you share*, small enough that the page usually weighs less than the model did:

| Model | Triangles | .glb | .html, renderer included |
|---|--:|--:|--:|
| [Toy car](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar), 6 textures | 108,936 | 5.4 MB | **3.3 MB** |
| Materials scene, 3 textures | 109,646 | 10.9 MB | **0.8 MB** |
| Quetzal, vertex colours | 1,713,756 | 107.4 MB | **14.5 MB** |
| [Water bottle](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/WaterBottle), almost all texture | 4,510 | 9.0 MB | 9.3 MB, or 0.8 MB with WebP textures |

The packing page converts textures to WebP; the command line leaves them untouched. For the geometry
alone, expect sizes close to Draco: better on the quetzal (14.0 against 14.6 MB), worse on the toy car
(2.9 against 2.1 MB).

## What you get

| | |
|---|---|
| ![](docs/images/materials.jpg) | ![](docs/images/night.jpg) |
| ![](docs/images/car.jpg) | ![](docs/images/page.jpg) |

- **Real materials**: metal, rough glass with absorption, clearcoat, thin-film iridescence, velvet, translucent leaves, alpha masks, emissive parts, normal maps.
- **Four lights**: studio, day, night and forest, switchable in the file.
- **Runs on what people have**: it measures the machine and adapts resolution and workload. It was developed on a processor with no GPU at all, where it is slow but works.
- **Orbit, zoom, save a picture**, with mouse, touch or keyboard. English and Spanish.
- **A picture instead of an error** when a browser has no WebGPU, for files made on the packing page.

## Speed

Measured in Chrome at 1280 × 720, up to seven bounces, on a desktop RTX 4060:

| Model | Opening the file to first picture | Samples per second | Scene in GPU memory |
|---|--:|--:|--:|
| Toy car | 2 s | 71 | 6 MB |
| Materials | 1.5 s | 52 | 6 MB |
| Quetzal | 5.6 s | 84 | 87 MB |

The picture is usable after a few samples, because a denoiser runs from the first one, and clean after a
few hundred. With no GPU, on two server cores, the toy car took 5 s per sample at 640 × 480: enough for a
still, not for smooth orbiting. By default the viewer lowers the resolution there.

## Options

```
quetzalli pack model.glb [-o model.html]
  --title TEXT      --light studio|day|night|forest   --no-floor
  --azimuth DEG     --elevation DEG                   --distance N   --fov DEG
  --aperture N      background blur, try 0.01
  --texture N       largest texture side in pixels
  --text            base64 page for places that only accept text
  --qz              only the scene, to load from your own page
```

The packing page exports whatever view, light and title you see on screen. To show a model inside another
site, use `<iframe src="model.html">`.

## Is it correct?

The tests render inside a uniformly white room, where any white object must vanish: mirrors, rough metal,
plastic and glass reflect between 98 % and 102 % of the light. Sampling the lamps directly and finding them
by chance give the same picture within 1.5 %. More in [how it works](docs/how-it-works.md).

## Limits

- Needs WebGPU: current Chrome, Edge, Safari, and Firefox where it is enabled.
- KTX2 textures are not supported yet. Draco and meshopt are.
- No animation yet; skinned models appear in their rest pose.
- The scene must fit in the GPU limits of the browser, in practice a few million triangles.
- A packed page contains your model. Someone determined can extract it, as with any web viewer.

## Quetzalli Studio

The repository also holds [Studio](studio/README.md), the offline renderer the project grew from: a
physically based CUDA path tracer in plain Python, with volumes, subsurface scattering, dispersion and
motion blur, checked against Mitsuba 3.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Good first projects: KTX2 textures, anisotropy, animation.


MIT, made by [DMLABS](https://dmlabs.mx). Third-party notices: [THIRD_PARTY.md](THIRD_PARTY.md).
