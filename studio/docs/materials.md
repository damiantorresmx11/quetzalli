# Materials

`scene.material(**parameters)` returns one principled material. Colours are linear RGB; use
`quetzalli.srgb("#c03020")` to convert. A scalar works wherever a colour does.

| Parameter | Default | Meaning |
|---|---|---|
| `base` | 0.8 | Albedo, or the reflectance at normal incidence for metals. Tints transmission. |
| `back` | none | Different `base` for the back side of open surfaces. |
| `vcol` | False | Multiply `base` by the vertex colours of the mesh. |
| `metallic` | 0 | Blend between dielectric and conductor. |
| `rough` | 0.5 | Perceptual roughness. GGX alpha is `rough ** 2`. |
| `ior`, `spec` | 1.5, 1 | Index of refraction and a multiplier for the dielectric highlight. |
| `coat`, `coat_rough` | 0, 0.05 | Clear varnish layer of index 1.5. |
| `sheen`, `sheen_rough`, `sheen_col` | 0, 0.4, 1 | Charlie sheen for cloth and moss. |
| `trans` | 0 | Rough refraction through a closed solid. |
| `atten` | 0 | Beer-Lambert absorption per unit length inside the solid. |
| `abbe` | 0 | Abbe number. Any positive value turns on dispersion; lower spreads more (glass is 25 to 65). |
| `thin`, `thin_col` | 0, 1 | Diffuse light crossing thin sheets: leaves, paper, feathers. |
| `sss`, `sss_r` | 0 | Random-walk subsurface scattering and its mean free path per channel. |
| `irid`, `film_nm`, `film_ior`, `film_var` | 0, 400, 1.4, 0 | Thin-film interference: weight, thickness in nanometres, film index and random thickness variation. |
| `emit` | 0 | Emitted radiance. Prefer light objects when you can: meshes are not sampled directly. |
| `emit_vcol` | false | Multiplies the emission by the vertex colours. |
| `xray` | 0 | See-through shell that glows at its outline, to show what is inside. Raise `max_depth` when many layers overlap, and place it with `shadow=False`. |
| `tex`, `tex_rough`, `tex_normal`, `tex_emit` | none | Handles from `scene.texture(image, linear=False)`. Roughness reads the green channel. |
| `bump`, `bump_strength`, `bump_freq` | none | Procedural relief: `skin`, `cloth`, `feather`, `bark`, `noise`, `leaf`, `hammered`, `brushed`. |
| `grime`, `grime_freq` | 0, 1 | Fractal variation of the base colour. |

## Recipes

```python
gold    = s.material(base=(1, .72, .3), metallic=1, rough=.2)
glass   = s.material(base=1, trans=1, rough=0)
diamond = s.material(base=1, trans=1, rough=0, ior=2.42, abbe=20)
jade    = s.material(base=(.24, .62, .38), rough=.16, coat=.6, sss=.9, sss_r=(.05, .13, .08))
leaf    = s.material(base=(.05, .15, .02), rough=.38, thin=.4, thin_col=(1.35, 1.15, .45))
quetzal = s.material(base=(.01, .2, .07), metallic=.85, rough=.42, irid=.75, film_nm=275, film_ior=1.5)
```

The last one is the green of a quetzal. A 275 nm film of index 1.5 has its second-order maximum near
550 nm, so the feather is green face on and slides to blue as the path through the film shortens at
grazing angles. Nothing in the shader knows about birds.

The film is computed as if it were free-standing: one of its two reflections flips phase, whatever the base.
The web viewer follows glTF instead, where a base denser than the film flips both, so the same green needs a
different thickness there.
