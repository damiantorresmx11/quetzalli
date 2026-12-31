//! Binary glTF reader: flattens the default scene (skins in their default pose) into one indexed mesh.
use crate::bvh::{cross, norm, sub, V3};
use serde_json::{json, Value as J};

type M4 = [[f64; 4]; 4]; // rows
const ID: M4 = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]];
fn mm(a: &M4, b: &M4) -> M4 { let mut o = [[0.; 4]; 4]; for i in 0..4 { for j in 0..4 { for k in 0..4 { o[i][j] += a[i][k] * b[k][j]; } } } o }
fn mp(m: &M4, p: V3) -> V3 { std::array::from_fn(|i| (m[i][0] * p[0] as f64 + m[i][1] * p[1] as f64 + m[i][2] * p[2] as f64 + m[i][3]) as f32) }
fn det(m: &M4) -> f64 { m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]) }
/// Cofactor matrix: transforms normals without a division.
fn mn(m: &M4, n: V3) -> V3 {
    let c = |i: usize, j: usize| { let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3); m[a][c] * m[b][d] - m[a][d] * m[b][c] };
    let s = det(m).signum();
    norm(std::array::from_fn(|i| (s * (c(i, 0) * n[0] as f64 + c(i, 1) * n[1] as f64 + c(i, 2) * n[2] as f64)) as f32))
}

pub struct Mesh { pub pos: Vec<V3>, pub nrm: Vec<V3>, pub uv: Vec<[f32; 2]>, pub col: Vec<V3>, pub idx: Vec<[u32; 3]>, pub mat: Vec<u16>, pub has_uv: bool, pub has_col: bool }
pub struct Scene { pub mesh: Mesh, pub materials: Vec<J>, pub images: Vec<(String, Vec<u8>)> }

struct R<'a> { j: J, bin: &'a [u8] }
fn u(v: &J) -> Option<usize> { v.as_u64().map(|x| x as usize) }
fn f(v: &J, d: f64) -> f64 { v.as_f64().unwrap_or(d) }
fn arr<const N: usize>(v: &J, d: [f64; N]) -> [f64; N] { match v.as_array() { Some(a) if a.len() >= N => std::array::from_fn(|i| f(&a[i], d[i])), _ => d } }

impl<'a> R<'a> {
    fn view(&self, i: usize) -> Result<(&'a [u8], usize), String> {
        let v = &self.j["bufferViews"][i];
        if u(&v["buffer"]).unwrap_or(0) != 0 { return Err("external buffers are not supported, export as .glb".into()); }
        let (o, n) = (u(&v["byteOffset"]).unwrap_or(0), u(&v["byteLength"]).ok_or("bad bufferView")?);
        Ok((self.bin.get(o..o.checked_add(n).ok_or("bad bufferView")?).ok_or("truncated file")?, u(&v["byteStride"]).unwrap_or(0)))
    }
    fn acc(&self, i: usize, want: usize) -> Result<Vec<f64>, String> {
        let a = &self.j["accessors"][i];
        if !a["sparse"].is_null() { return Err("sparse accessors are not supported".into()); }
        let n = u(&a["count"]).ok_or("bad accessor")?;
        let c = match a["type"].as_str() { Some("SCALAR") => 1, Some("VEC2") => 2, Some("VEC3") => 3, Some("VEC4") => 4, Some("MAT4") => 16, _ => return Err("bad accessor type".into()) };
        let t = u(&a["componentType"]).unwrap_or(0);
        let sz = match t { 5120 | 5121 => 1, 5122 | 5123 => 2, 5125 | 5126 => 4, _ => return Err("bad component type".into()) };
        let Some(bv) = u(&a["bufferView"]) else { return Ok(vec![0.0; n * want]) };
        let (b, st) = self.view(bv)?;
        let off = u(&a["byteOffset"]).unwrap_or(0);
        let st = if st == 0 { sz * c } else { st };
        if n > 0 && off + st * (n - 1) + sz * c > b.len() { return Err("truncated accessor".into()); }
        let nz = a["normalized"].as_bool().unwrap_or(false);
        let mut o = Vec::with_capacity(n * want);
        for k in 0..n { for q in 0..want {
            if q >= c { o.push(1.0); continue; }
            let p = &b[off + k * st + q * sz..];
            o.push(match t {
                5120 => { let x = p[0] as i8 as f64; if nz { (x / 127.).max(-1.) } else { x } }
                5121 => { let x = p[0] as f64; if nz { x / 255. } else { x } }
                5122 => { let x = i16::from_le_bytes([p[0], p[1]]) as f64; if nz { (x / 32767.).max(-1.) } else { x } }
                5123 => { let x = u16::from_le_bytes([p[0], p[1]]) as f64; if nz { x / 65535. } else { x } }
                5125 => u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as f64,
                _ => f32::from_le_bytes([p[0], p[1], p[2], p[3]]) as f64,
            });
        } }
        Ok(o)
    }
    fn local(&self, n: &J) -> M4 {
        if let Some(a) = n["matrix"].as_array() { let mut m = ID; for (i, x) in a.iter().enumerate().take(16) { m[i % 4][i / 4] = f(x, 0.); } return m; }
        let (t, q, s) = (arr(&n["translation"], [0.; 3]), arr(&n["rotation"], [0., 0., 0., 1.]), arr(&n["scale"], [1.; 3]));
        let [x, y, z, w] = q;
        let r = [[1. - 2. * (y * y + z * z), 2. * (x * y - z * w), 2. * (x * z + y * w)], [2. * (x * y + z * w), 1. - 2. * (x * x + z * z), 2. * (y * z - x * w)], [2. * (x * z - y * w), 2. * (y * z + x * w), 1. - 2. * (x * x + y * y)]];
        let mut m = ID;
        for i in 0..3 { for j in 0..3 { m[i][j] = r[i][j] * s[j]; } m[i][3] = t[i]; }
        m
    }
}

pub fn read(data: &[u8]) -> Result<Scene, String> {
    let w = |o: usize| data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).ok_or("truncated file".to_string());
    if data.get(..4) != Some(b"glTF") { return Err("this is not a .glb file".into()); }
    let n = w(12)?;
    let j: J = serde_json::from_slice(data.get(20..20 + n).ok_or("truncated file")?).map_err(|e| format!("bad glTF JSON: {e}"))?;
    let bin = if data.len() > 28 + n { &data[28 + n..(28 + n + w(20 + n)?).min(data.len())] } else { &[][..] };
    for e in j["extensionsRequired"].as_array().into_iter().flatten() {
        match e.as_str().unwrap_or("") {
            "KHR_draco_mesh_compression" | "EXT_meshopt_compression" | "KHR_meshopt_compression" => return Err("Draco and meshopt meshes have to be decompressed first, see decompress.mjs".into()),
            "KHR_texture_basisu" => return Err("KTX2 textures are not supported yet, use PNG, JPEG or WebP".into()),
            _ => {}
        }
    }
    let r = R { j, bin };
    let empty = vec![];
    let nodes = r.j["nodes"].as_array().unwrap_or(&empty);
    let mut world = vec![None; nodes.len()];
    let roots: Vec<usize> = match r.j["scenes"][u(&r.j["scene"]).unwrap_or(0)]["nodes"].as_array() { Some(a) => a.iter().filter_map(u).collect(), None => (0..nodes.len()).collect() };
    let mut st: Vec<(usize, M4)> = roots.iter().map(|&i| (i, ID)).collect();
    let mut order = vec![];
    while let Some((i, p)) = st.pop() {
        if i >= nodes.len() || world[i].is_some() { continue; }
        let m = mm(&p, &r.local(&nodes[i]));
        world[i] = Some(m);
        order.push(i);
        for c in nodes[i]["children"].as_array().into_iter().flatten().filter_map(u) { st.push((c, m)); }
    }

    // textures: unique (image) list, so that shared pictures travel once
    let mut images = vec![];
    let mut imap = std::collections::HashMap::new();
    let mut warn = vec![];
    let mut tex = |t: &J| -> i64 {
        let Some(ti) = u(&t["index"]) else { return -1 };
        let tj = &r.j["textures"][ti];
        let Some(src) = u(&tj["extensions"]["EXT_texture_webp"]["source"]).or(u(&tj["source"])) else { return -1 };
        if let Some(&k) = imap.get(&src) { return k; }
        let im = &r.j["images"][src];
        let got = u(&im["bufferView"]).and_then(|v| r.view(v).ok()).map(|v| v.0.to_vec());
        let k = match got { Some(b) => { let ty = im["mimeType"].as_str().map(String::from).unwrap_or_else(|| if b.starts_with(b"\x89PNG") { "image/png".into() } else { "image/jpeg".into() }); images.push((ty, b)); images.len() as i64 - 1 } None => { warn.push(src); -1 } };
        imap.insert(src, k);
        k
    };
    let mut materials = vec![];
    let default = json!({});
    let list: Vec<&J> = r.j["materials"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    for m in list.iter().copied().chain(std::iter::once(&default)) {
        let (p, e) = (&m["pbrMetallicRoughness"], &m["extensions"]);
        let is_default = m.as_object().is_some_and(|o| o.is_empty());
        let c = arr(&p["baseColorFactor"], [1.; 4]);
        let sg = &e["KHR_materials_pbrSpecularGlossiness"];
        let (c, bt) = if sg.is_object() { (arr(&sg["diffuseFactor"], [1.; 4]), &sg["diffuseTexture"]) } else { (c, &p["baseColorTexture"]) };
        let vol = &e["KHR_materials_volume"];
        let (ad, ac) = (f(&vol["attenuationDistance"], f64::INFINITY), arr(&vol["attenuationColor"], [1.; 3]));
        let sig: Vec<f64> = ac.iter().map(|c| if ad.is_finite() && ad > 0. { -c.max(1e-3).ln() / ad } else { 0. }).collect();
        let es = f(&e["KHR_materials_emissive_strength"]["emissiveStrength"], 1.);
        let em = arr(&m["emissiveFactor"], [0.; 3]).map(|x| x * es);
        let ir = &e["KHR_materials_iridescence"];
        let mode = m["alphaMode"].as_str().unwrap_or("OPAQUE");
        let xf = &bt["extensions"]["KHR_texture_transform"];
        materials.push(json!({
            "name": m["name"].as_str().unwrap_or(""),
            "base": [c[0], c[1], c[2]], "alpha": if mode == "OPAQUE" { 1. } else { c[3] },
            "cutoff": match mode { "MASK" => f(&m["alphaCutoff"], 0.5), "BLEND" => -1., _ => 0. },
            "emissive": em,
            "metallic": if is_default || sg.is_object() { 0. } else { f(&p["metallicFactor"], 1.) },
            "roughness": if is_default { 0.6 } else if sg.is_object() { 1. - f(&sg["glossinessFactor"], 1.) } else { f(&p["roughnessFactor"], 1.) },
            "ior": f(&e["KHR_materials_ior"]["ior"], 1.5),
            "transmission": f(&e["KHR_materials_transmission"]["transmissionFactor"], 0.),
            "volume": vol.is_object() && f(&vol["thicknessFactor"], 0.) > 0.,
            "sigma": sig,
            "clearcoat": f(&e["KHR_materials_clearcoat"]["clearcoatFactor"], 0.), "clearcoatRoughness": f(&e["KHR_materials_clearcoat"]["clearcoatRoughnessFactor"], 0.),
            "iridescence": f(&ir["iridescenceFactor"], 0.), "film": f(&ir["iridescenceThicknessMaximum"], 400.), "filmIor": f(&ir["iridescenceIor"], 1.3),
            "diffuseTransmission": f(&e["KHR_materials_diffuse_transmission"]["diffuseTransmissionFactor"], 0.),
            "diffuseTransmissionColor": arr(&e["KHR_materials_diffuse_transmission"]["diffuseTransmissionColorFactor"], [1.; 3]),
            "sheen": arr(&e["KHR_materials_sheen"]["sheenColorFactor"], [0.; 3]), "sheenRoughness": f(&e["KHR_materials_sheen"]["sheenRoughnessFactor"], 0.),
            "unlit": e["KHR_materials_unlit"].is_object(),
            "baseTexture": tex(bt), "ormTexture": tex(&p["metallicRoughnessTexture"]), "normalTexture": tex(&m["normalTexture"]), "emissiveTexture": tex(&m["emissiveTexture"]),
            "normalScale": f(&m["normalTexture"]["scale"], 1.),
            "uvOffset": arr(&xf["offset"], [0.; 2]), "uvScale": arr(&xf["scale"], [1.; 2]), "uvRotation": f(&xf["rotation"], 0.),
        }));
    }
    let nmat = materials.len();

    let mut o = Mesh { pos: vec![], nrm: vec![], uv: vec![], col: vec![], idx: vec![], mat: vec![], has_uv: false, has_col: false };
    for &ni in &order {
        let nd = &nodes[ni];
        let Some(mi) = u(&nd["mesh"]) else { continue };
        let m = world[ni].unwrap();
        // rest pose of a skinned mesh: the joints decide, the node transform is ignored
        let skin = match u(&nd["skin"]) {
            Some(si) => {
                let s = &r.j["skins"][si];
                let js: Vec<usize> = s["joints"].as_array().into_iter().flatten().filter_map(u).collect();
                let ib = match u(&s["inverseBindMatrices"]) { Some(a) => r.acc(a, 16)?, None => vec![] };
                Some(js.iter().enumerate().map(|(k, &q)| { let mut b = ID; if ib.len() >= k * 16 + 16 { for x in 0..16 { b[x % 4][x / 4] = ib[k * 16 + x]; } } mm(&world.get(q).copied().flatten().unwrap_or(ID), &b) }).collect::<Vec<M4>>())
            }
            None => None,
        };
        for p in r.j["meshes"][mi]["primitives"].as_array().into_iter().flatten() {
            let mode = u(&p["mode"]).unwrap_or(4);
            if !(4..=6).contains(&mode) { continue; }
            let a = &p["attributes"];
            let Some(pa) = u(&a["POSITION"]) else { continue };
            let pos = r.acc(pa, 3)?;
            let nv = pos.len() / 3;
            let base = o.pos.len() as u32;
            let v3 = |x: &[f64], i: usize| -> V3 { [x[i * 3] as f32, x[i * 3 + 1] as f32, x[i * 3 + 2] as f32] };
            let nr = match u(&a["NORMAL"]) { Some(k) => Some(r.acc(k, 3)?), None => None }.filter(|x| x.len() == nv * 3);
            let mk = u(&p["material"]).filter(|&k| k + 1 < nmat).unwrap_or(nmat - 1);
            let set = if u(&r.j["materials"][mk]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"]) == Some(1) { "TEXCOORD_1" } else { "TEXCOORD_0" };
            let uv = match u(&a[set]) { Some(k) => Some(r.acc(k, 2)?), None => None }.filter(|x| x.len() == nv * 2);
            let co = match u(&a["COLOR_0"]) { Some(k) => Some(r.acc(k, 3)?), None => None }.filter(|x| x.len() == nv * 3);
            let sk = match (&skin, u(&a["JOINTS_0"]), u(&a["WEIGHTS_0"])) { (Some(_), Some(x), Some(y)) => Some((r.acc(x, 4)?, r.acc(y, 4)?)), _ => None };
            let xm = &materials[mk];
            let (so, ss, sr) = (arr(&xm["uvOffset"], [0.; 2]), arr(&xm["uvScale"], [1.; 2]), f(&xm["uvRotation"], 0.));
            for i in 0..nv {
                let mut q = m;
                if let (Some(s), Some((jo, we))) = (&skin, &sk) {
                    q = [[0.; 4]; 4];
                    let t: f64 = (0..4).map(|k| we[i * 4 + k]).sum::<f64>().max(1e-9);
                    for k in 0..4 { let w = we[i * 4 + k] / t; if w > 0. { if let Some(b) = s.get(jo[i * 4 + k] as usize) { for x in 0..4 { for y in 0..4 { q[x][y] += w * b[x][y]; } } } } }
                }
                o.pos.push(mp(&q, v3(&pos, i)));
                o.nrm.push(match &nr { Some(n) => mn(&q, v3(n, i)), None => [0.; 3] });
                o.uv.push(match &uv { Some(t) => { let (x, y) = (t[i * 2] * ss[0], t[i * 2 + 1] * ss[1]); let (s, c) = sr.sin_cos(); [(c * x + s * y + so[0]) as f32, (-s * x + c * y + so[1]) as f32] } None => [0.; 2] });
                o.col.push(match &co { Some(c) => v3(c, i), None => [1.; 3] });
            }
            o.has_uv |= uv.is_some() && ["baseTexture", "ormTexture", "normalTexture", "emissiveTexture"].iter().any(|k| materials[mk][*k].as_i64() != Some(-1));
            o.has_col |= co.is_some();
            let ix: Vec<u32> = match u(&p["indices"]) { Some(k) => r.acc(k, 1)?.iter().map(|&x| x as u32).collect(), None => (0..nv as u32).collect() };
            let flip = skin.is_none() && det(&m) < 0.;
            let mut tri = |a: u32, b: u32, c: u32| {
                if a as usize >= nv || b as usize >= nv || c as usize >= nv || a == b || b == c || a == c { return; }
                let (b, c) = if flip { (c, b) } else { (b, c) };
                o.idx.push([base + a, base + b, base + c]);
                o.mat.push(mk as u16);
            };
            match mode {
                4 => for t in ix.chunks_exact(3) { tri(t[0], t[1], t[2]) },
                5 => for i in 2..ix.len() { if i % 2 == 0 { tri(ix[i - 2], ix[i - 1], ix[i]) } else { tri(ix[i - 1], ix[i - 2], ix[i]) } },
                _ => for i in 2..ix.len() { tri(ix[0], ix[i - 1], ix[i]) },
            }
        }
    }
    if o.idx.is_empty() { return Err("the file has no triangles".into()); }
    // flat normals where the file has none (vertices are split so that facets stay flat)
    let flat: Vec<bool> = o.nrm.iter().map(|n| *n == [0.; 3]).collect();
    for t in 0..o.idx.len() {
        if !o.idx[t].iter().any(|&i| flat[i as usize]) { continue; }
        let [a, b, c] = o.idx[t].map(|i| o.pos[i as usize]);
        let g = norm(cross(sub(b, a), sub(c, a)));
        o.idx[t] = o.idx[t].map(|i| { let i = i as usize; o.pos.push(o.pos[i]); o.nrm.push(g); o.uv.push(o.uv[i]); o.col.push(o.col[i]); o.pos.len() as u32 - 1 });
    }
    Ok(Scene { mesh: o, materials, images })
}
