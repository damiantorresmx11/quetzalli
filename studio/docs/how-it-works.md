# How it works

## Wavefront loop

A path is a row in a set of arrays (`core/types.py`). Every bounce runs a few short kernels, each
over a compact queue of path indices:

```
raygen -> trace -> miss
             |---> medium  ---> shadow queue, next queue
             '---> surface ---> shadow queue, next queue
                      '-------> subsurface walk ---> shadow queue, next queue
          shadow (adds direct light)   ... repeat with the next queue
```

Short kernels keep GPU threads coherent and, on Windows, stay far below the driver watchdog.

## Geometry

Two levels: a `wp.Bvh` over instance bounds and one `wp.Mesh` per unique mesh. Moving a mesh refits
its BVH; moving an instance only rebuilds the small top level. Dense, heavily overlapping foliage is
better merged with `geometry.bake`, which trades memory for a single tighter hierarchy.

## Sampling

- Owen-scrambled Sobol points, padded by dimension pairs, with one independent sequence per pixel.
- Next-event estimation towards one light per vertex, chosen in proportion to estimated power, plus
  BSDF sampling. Both are combined with the power heuristic for every kind of light.
- Environment maps are importance sampled through marginal and conditional CDFs of a slightly
  dilated luminance, so bilinear lookups never land where the density is zero.
- Adaptive mode compares two half buffers per 8x8 tile and drops tiles that agree.

## Surfaces

GGX with visible-normal sampling, exact dielectric Fresnel, and a tabulated directional albedo used
for multiple-scattering compensation and for energy conservation between the specular layer and the
diffuse base. Subsurface scattering is a brute-force random walk with spectral MIS and the albedo
inversion of Kulla and Conty. Dispersion gives each path one hero wavelength at birth.

## Volumes

Height fog (optionally broken up by noise) and one dense density grid. Free flights use delta
tracking and shadow rays use ratio tracking, except for plain exponential fog, whose optical depth
has a closed form. The two media are tracked independently and the nearest event wins, so thin haze
never pays for a dense plume.

## Sky

`sky.bake` integrates single scattering through Rayleigh, Mie and ozone layers of a spherical
atmosphere and adds higher orders with the series of Hillaire. The result is an ordinary lat-long map
plus a sun direction and radiance.

## Image pipeline

Albedo and normal are prefiltered and guide Open Image Denoise, on the GPU when possible. For
animation, `Temporal` reprojects the previous denoised frame with depth and both cameras, clips it to
local statistics and blends. `Image.save` writes linear EXR with all feature buffers, or tone-mapped
PNG and JPEG (AgX by default).

## References

- Laine, Karras, Aila. *Megakernels Considered Harmful*, HPG 2013.
- Dupuy, Benyoub. *Sampling Visible GGX Normals with Spherical Caps*, 2023.
- Walter et al. *Microfacet Models for Refraction through Rough Surfaces*, EGSR 2007.
- Kulla, Conty. *Revisiting Physically Based Shading at Imageworks*, SIGGRAPH 2017 course.
- Burley. *Practical Hash-based Owen Scrambling*, JCGT 2020.
- Novak et al. *Monte Carlo Methods for Volumetric Light Transport Simulation*, 2018.
- Hillaire. *A Scalable and Production Ready Sky and Atmosphere Rendering Technique*, EGSR 2020.
