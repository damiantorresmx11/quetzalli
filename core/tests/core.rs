use quetzalli_core::{bvh::*, codec, glb, load, pack};

struct Rng(u64);
impl Rng { fn f(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 40) as f32 / (1u64 << 24) as f32 } }

fn soup(n: usize, r: &mut Rng) -> glb::Mesh {
    let mut m = glb::Mesh { pos: vec![], nrm: vec![], uv: vec![], col: vec![], idx: vec![], mat: vec![], has_uv: true, has_col: true };
    for i in 0..n {
        let c = [r.f() * 10., r.f() * 4., r.f() * 6.];
        for _ in 0..3 {
            m.pos.push(add(c, [r.f() - 0.5, r.f() - 0.5, r.f() - 0.5]));
            m.nrm.push(norm([r.f() - 0.5, r.f() - 0.5, r.f() - 0.5]));
            m.uv.push([r.f() * 3. - 1., r.f()]);
            m.col.push([r.f(), r.f(), r.f()]);
        }
        let k = i as u32 * 3;
        m.idx.push([k, k + 1, k + 2]);
        m.mat.push((i % 3) as u16);
    }
    m
}

#[test]
fn geometry_survives_the_codec() {
    let m = soup(5000, &mut Rng(7));
    let (i, bytes) = codec::encode(&m, 3);
    let d = codec::decode(&bytes).unwrap();
    assert_eq!((d.nt, i.nt), (5000, 5000));
    // triangles may be reordered, so look every one up by its centre
    let key = |a: V3, b: V3, c: V3| add(add(a, b), c);
    let mut src: Vec<(V3, usize)> = m.idx.iter().enumerate().map(|(k, t)| (key(m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]), k)).collect();
    src.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let tol = i.step * 2.0;
    for (t, q) in d.qt.iter().enumerate() {
        let v = q.map(|p| grid(i.lo, i.step, p));
        let c = key(v[0], v[1], v[2]);
        let from = src.partition_point(|s| s.0[0] < c[0] - tol);
        let hit = src[from..].iter().take_while(|s| s.0[0] <= c[0] + tol).find(|s| (0..3).all(|k| (s.0[k] - c[k]).abs() <= tol));
        let k = hit.expect("triangle lost").1;
        assert_eq!(d.mat[t], m.mat[k]);
        // the first corner may rotate; every decoded corner must exist in the source with its attributes
        for j in 0..3 {
            let e = m.idx[k].iter().map(|&x| x as usize).find(|&x| (0..3).all(|a| (m.pos[x][a] - v[j][a]).abs() <= i.step)).expect("corner lost");
            let u = d.uv[d.idx[t][j] as usize];
            let r = i.uv[d.mat[t] as usize];
            for a in 0..2 { assert!((r[a] + r[a + 2] * u[a] as f32 / 65535. - m.uv[e][a]).abs() < 1e-3); }
            assert_eq!(d.nrm[d.idx[t][j] as usize], codec::oct(m.nrm[e], 4095.));
            assert_eq!(d.col[d.idx[t][j] as usize], codec::rgb565(m.col[e]));
        }
    }
}

#[test]
fn quantised_bvh_matches_brute_force() {
    let r = &mut Rng(3);
    let (i, bytes) = codec::encode(&soup(3000, r), 3);
    let d = codec::decode(&bytes).unwrap();
    let s = Scene8::new(&d.qt, &d.mat, i.lo, i.step);
    assert_eq!(s.tris.len(), 3000);
    let (mut hits, n) = (0, 4000);
    for _ in 0..n {
        let o = [r.f() * 14. - 2., r.f() * 8. - 2., r.f() * 10. - 2.];
        let v = norm([r.f() - 0.5, r.f() - 0.5, r.f() - 0.5]);
        let mut t = f32::INFINITY;
        for q in &s.tris { if let Some(h) = tri(o, v, s.vert(q, 0), s.vert(q, 1), s.vert(q, 2), t) { t = h.0; } }
        let got = s.trace(o, v, f32::INFINITY, false);
        if t.is_finite() { hits += 1; assert!((got.0 - t).abs() <= 1e-5 * t.max(1.0), "{} {}", got.0, t); assert!(s.trace(o, v, f32::INFINITY, true).1 != u32::MAX); } else { assert_eq!(got.1, u32::MAX); }
    }
    assert!(hits > n / 10);
}

fn file(json: &str, bin: &[u8]) -> Vec<u8> {
    let (mut j, mut b) = (json.as_bytes().to_vec(), bin.to_vec());
    while j.len() % 4 != 0 { j.push(b' ') }
    while b.len() % 4 != 0 { b.push(0) }
    let mut o = b"glTF".to_vec();
    for x in [2, (28 + j.len() + b.len()) as u32, j.len() as u32] { o.extend(x.to_le_bytes()); }
    o.extend(b"JSON"); o.extend(&j);
    o.extend((b.len() as u32).to_le_bytes()); o.extend(b"BIN\0"); o.extend(&b);
    o
}
const TRIANGLE: &str = r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"translation":[5,0,0]}],
 "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
 "bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]}"#;
fn floats(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

#[test]
fn smallest_file_with_a_node_transform() {
    let o = pack(&file(TRIANGLE, &floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.]))).unwrap();
    let j: serde_json::Value = serde_json::from_slice(&o[0]).unwrap();
    assert_eq!(j["triangles"], 1);
    assert!((j["lo"][0].as_f64().unwrap() - 5.0).abs() < 1e-3);
    let l = load(&o[1], [5., 0., 0.], j["step"].as_f64().unwrap() as f32).unwrap();
    assert_eq!((l[0].len() % 80, l[1].len(), l[2].len()), (0, 20, 12));
}

#[test]
fn broken_files_give_an_error_and_never_panic() {
    let good = file(TRIANGLE, &floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.]));
    assert!(pack(b"").is_err());
    assert!(pack(b"solid not a glb file at all").is_err());
    for n in 0..good.len() { let _ = pack(&good[..n]); }
    let r = &mut Rng(11);
    for _ in 0..20000 { let mut b = good.clone(); for _ in 0..1 + (r.f() * 3.) as usize { let k = (r.f() * b.len() as f32) as usize % b.len(); b[k] = (r.f() * 256.) as u8; } let _ = pack(&b); }
    let draco = TRIANGLE.replace(r#""asset""#, r#""extensionsRequired":["KHR_draco_mesh_compression"],"asset""#);
    assert!(pack(&file(&draco, &[0; 36])).err().unwrap().contains("Draco"));
    let geo = pack(&good).unwrap()[1].clone();
    for n in 0..geo.len() { let _ = load(&geo[..n], [0.; 3], 1e-4); }
    for _ in 0..20000 { let mut b = geo.clone(); let k = (r.f() * b.len() as f32) as usize % b.len(); b[k] = (r.f() * 256.) as u8; let _ = load(&b, [0.; 3], 1e-4); }
}
