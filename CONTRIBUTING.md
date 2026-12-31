# Contributing

| Part | Where | Tests |
|---|---|---|
| glTF reader, geometry codec, BVH (Rust, no dependencies beyond serde_json) | `core/` | `cd core && cargo test --release` |
| Path tracer and viewer (WGSL, plain JavaScript) | `viewer/` | `npm i && npm test` (needs Chrome, a GPU is optional) |
| Command line and packing page | `cli.mjs`, `pack.mjs`, `web/` | same |
| Offline renderer (Python, NVIDIA Warp) | `studio/` | `cd studio && pip install -e .[test] && pytest` |

1. After changing `core/`, run `npm run wasm` and commit `dist/quetzalli.wasm`.
2. Changes to light transport need a test that would fail without them: a furnace test, a comparison
   with a reference, or two estimators that must agree.
3. The viewer has no dependencies and must keep working from `file://` with the network off.

Found a model that looks wrong? Open an issue with the .glb, or a link to it, and a screenshot of the
same model in another viewer.
