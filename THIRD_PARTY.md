# Third-party notices

| Work | Use | Licence |
|---|---|---|
| [serde_json](https://github.com/serde-rs/json), [bytemuck](https://github.com/Lokathor/bytemuck) | compiled into `dist/quetzalli.wasm` | MIT or Apache-2.0; Zlib, Apache-2.0 or MIT |
| [Draco](https://github.com/google/draco) decoder, `vendor/draco_*` | reads compressed models while packing | Apache-2.0 |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) decoder, `vendor/meshopt_decoder.mjs` | reads compressed models while packing | MIT |
| AgX | polynomial fit by Benjamin Wrensch of Troy Sobotka's AgX | MIT |
| [Toy Car](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar), Khronos glTF Sample Assets | example on the packing page and picture in the README | CC0 1.0 |

The compressed BVH follows the layout published by Ylitie, Karras and Laine (HPG 2017); the energy
compensation follows Turquin (2019). No code from those works is included.

The notices for the offline renderer are in [studio/THIRD_PARTY.md](studio/THIRD_PARTY.md).
