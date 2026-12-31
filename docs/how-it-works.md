# How `pack` works

```
model.glb ─► Rust core (wasm, 190 KB) ─► quantised geometry ─► gzip ─┐
             textures, untouched ────────────────────────────────────┼─► model.html
             wasm + WGSL + viewer ───────────────────────────────────┘
```

## Getting small

**Geometry.** Positions are snapped to one 16-bit grid that covers the model, equal vertices are
merged, triangles keep their order and vertices are renumbered by first use. Indices are stored as the
distance to the highest index seen so far, and every other attribute as the difference from the previous
vertex, split into byte planes. gzip then finds what is left. Normals take 24 bits (octahedral), texture
coordinates 32 bits within the range each material uses, vertex colours 16 bits.

**No base64.** A page that embeds binary data as base64 grows by a third. Here the scene sits in an HTML
comment as raw bytes, in a page declared as `windows-1252`, a charset that maps all 256 bytes to
distinct characters. Only four bytes need escaping (NUL, CR, `=` and `>`), which costs about 1.6 %. If a
server announces another charset, the page fetches itself and reads the bytes directly. The rest of the
page is pure ASCII, so it reads the same either way. `--text` falls back to base64 for places that only
accept text.

**The index is not shipped.** The BVH is built when the page opens, in a worker.

## Getting fast

The BVH has eight children per node, with child boxes quantised to 8 bits relative to their parent: 80
bytes per node, in the spirit of [Ylitie et al. 2017](https://research.nvidia.com/publication/2017-07_efficient-incoherent-ray-traversal-gpus-through-compressed-wide-bvhs).
Triangles take 20 bytes because their corners stay on the 16-bit grid. Neighbouring triangles share exactly
the same grid points, so quantisation opens no cracks.

The viewer draws in horizontal bands and adjusts their height so that each one takes about 45 ms, which
keeps weak GPUs responsive. On opening it times one frame at a quarter of the resolution, picks the size
that machine can refine quickly, and raises it to full resolution once the picture has settled.

## Light

Unidirectional path tracing in one WGSL compute shader: next-event estimation with multiple importance
sampling, GGX with visible-normal sampling and energy compensation, clearcoat, thin-film interference, cloth sheen,
rough glass with absorption, diffuse transmission, alpha masks and blending. A variance-guided à-trous
filter cleans the light separately from textures, so that detail survives. Tone mapping is AgX.

## What the tests check

- 5,000 random triangles go through the codec and come back within one grid step, with their attributes.
- 4,000 random rays give the same hit through the BVH as by testing every triangle.
- 40,000 randomly damaged files produce an error or a picture, never a crash.
- Inside a uniformly white room, white materials reflect 98 % to 102 % of the light.
- Sampling the lamps directly and finding them by chance give the same picture within 1.5 %.

## Supported glTF

Core materials with base colour, metallic-roughness, normal and emissive textures (PNG, JPEG, WebP),
vertex colours, alpha mask and blend, node transforms, skins in their rest pose, strips and fans, and the
extensions `clearcoat`, `transmission`, `volume`, `ior`, `iridescence`, `sheen`, `emissive_strength`,
`diffuse_transmission`, `texture_transform`, `unlit` and `pbrSpecularGlossiness` factors.

Draco and meshopt files are decompressed while packing; the decoders do not travel in the page.

Not yet: KTX2 textures, animation, anisotropy, dispersion, and textures that
drive the extensions (their factors are used). Occlusion maps are ignored on purpose: the light is computed.
