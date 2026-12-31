# Validation

`pytest` runs three groups of tests. All of them also run on a CPU, so CI needs no GPU.

**Energy** (`tests/test_energy.py`). A non-absorbing sphere inside a uniform white environment must
vanish. Diffuse, metal, plastic, coated, glass and leaf-like materials stay within 1 to 6 % of
unity. Rough glass is allowed 8 %, because single-scattering refraction does lose energy.

**Reference** (`tests/test_mitsuba.py`). Four scenes are described independently for Quetzalli and
for [Mitsuba 3](https://mitsuba-renderer.org) and compared after block averaging:

| Scene | Exercises | Mean difference |
|---|---|---|
| Diffuse Cornell box | interreflection, area light | 0.07 % |
| Rough glass caustic | refraction, MIS | 0.4 % |
| Metal under an environment map | GGX, importance sampling | 0.04 % |
| Sphere light in fog | multiple scattering, phase function | 0.7 % |

**Features** (`tests/test_features.py`). Instancing against baked geometry, refitting against
rebuilding, adaptive sampling against a converged reference, closed-form fog against ratio tracking,
EXR round trips, temporal accumulation and error messages.

Two deliberate differences from Mitsuba are accounted for in the tests: area lights here are pure
emitters that do not block light, and rough metals include multiple scattering between microfacets.
