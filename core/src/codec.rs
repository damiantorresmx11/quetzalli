//! Compact geometry stream. Vertices are quantised, welded, ordered by first use and delta coded in
//! byte planes, which is what makes gzip effective on them.
use crate::bvh::*;
use crate::glb::Mesh;
use std::collections::HashMap;

pub struct Info { pub lo: V3, pub step: f32, pub nv: usize, pub nt: usize, pub uv: Vec<[f32; 4]> }

pub fn oct(n: V3, m: f32) -> [u16; 2] {
    let s = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let (mut x, mut y) = (n[0] / s, n[1] / s);
    if n[2] < 0.0 { let (a, b) = (x, y); x = (1.0 - b.abs()) * if a < 0.0 { -1.0 } else { 1.0 }; y = (1.0 - a.abs()) * if b < 0.0 { -1.0 } else { 1.0 }; }
    [((x * 0.5 + 0.5) * m).round() as u16, ((y * 0.5 + 0.5) * m).round() as u16]
}
/// RGB565 on a square-root curve, so dark colours keep their precision.
pub fn rgb565(c: V3) -> u16 { let q = |x: f32, m: f32| (x.clamp(0.0, 1.0).sqrt() * m).round() as u16; q(c[0], 31.0) << 11 | q(c[1], 63.0) << 5 | q(c[2], 31.0) }

fn varint(o: &mut Vec<u8>, mut v: u32) { while v > 127 { o.push(v as u8 | 128); v >>= 7; } o.push(v as u8); }
fn planes(o: &mut Vec<u8>, v: impl Iterator<Item = u16> + Clone) {
    let mut lo = vec![]; let mut hi = vec![]; let mut p = 0i16;
    for x in v { let d = (x as i16).wrapping_sub(p); p = x as i16; let z = ((d << 1) ^ (d >> 15)) as u16; lo.push(z as u8); hi.push((z >> 8) as u8); }
    o.extend(lo); o.extend(hi);
}

pub fn encode(m: &Mesh, nmat: usize) -> (Info, Vec<u8>) {
    let mut b = Aabb::EMPTY;
    for t in &m.idx { for &i in t { b.grow(m.pos[i as usize]); } }
    let d = sub(b.hi, b.lo);
    let step = (d[0].max(d[1]).max(d[2]) / 65535.0).max(1e-20);
    let q = |p: V3| -> [u16; 3] { std::array::from_fn(|k| ((p[k] - b.lo[k]) / step).round().clamp(0.0, 65535.0) as u16) };
    let mut ub = vec![[f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]; nmat];
    for (t, &k) in m.idx.iter().zip(&m.mat) { for &i in t { let (u, r) = (m.uv[i as usize], &mut ub[k as usize]); for a in 0..2 { r[a] = r[a].min(u[a]); r[a + 2] = r[a + 2].max(u[a]); } } }
    let uv: Vec<[f32; 4]> = ub.iter().map(|r| if r[0].is_finite() { [r[0], r[1], (r[2] - r[0]).max(1e-9), (r[3] - r[1]).max(1e-9)] } else { [0., 0., 1., 1.] }).collect();
    type K = ([u16; 3], [u16; 2], [u16; 2], u16);
    let mut map: HashMap<K, u32> = HashMap::with_capacity(m.pos.len());
    let (mut vs, mut ix): (Vec<K>, Vec<u8>) = (vec![], vec![]);
    let (mut mats, mut nt) = (vec![], 0usize);
    for (t, &k) in m.idx.iter().zip(&m.mat) {
        let key = t.map(|i| { let i = i as usize; let r = uv[k as usize];
            (q(m.pos[i]), oct(m.nrm[i], 4095.0), if m.has_uv { std::array::from_fn(|a| ((m.uv[i][a] - r[a]) / r[a + 2] * 65535.0).round().clamp(0.0, 65535.0) as u16) } else { [0; 2] }, if m.has_col { rgb565(m.col[i]) } else { 0 }) });
        if key[0].0 == key[1].0 || key[1].0 == key[2].0 || key[0].0 == key[2].0 { continue; }
        for v in key { let n = vs.len() as u32; let i = *map.entry(v).or_insert_with(|| { vs.push(v); n }); varint(&mut ix, if i == n { 0 } else { n - i }); }
        match mats.last_mut() { Some((a, c)) if *a == k => *c += 1, _ => mats.push((k, 1u32)) }
        nt += 1;
    }
    let mut o = vec![];
    for x in [vs.len() as u32, nt as u32, m.has_uv as u32, m.has_col as u32, ix.len() as u32, mats.len() as u32] { o.extend(x.to_le_bytes()); }
    for (k, c) in &mats { o.extend((*k as u32).to_le_bytes()); o.extend(c.to_le_bytes()); }
    o.extend(ix);
    for a in 0..3 { planes(&mut o, vs.iter().map(|v| v.0[a])); }
    for a in 0..2 { planes(&mut o, vs.iter().map(|v| v.1[a])); }
    if m.has_uv { for a in 0..2 { planes(&mut o, vs.iter().map(|v| v.2[a])); } }
    if m.has_col { planes(&mut o, vs.iter().map(|v| v.3)); }
    (Info { lo: b.lo, step, nv: vs.len(), nt, uv }, o)
}

pub struct Decoded { pub nt: usize, pub qt: Vec<[[u16; 3]; 3]>, pub mat: Vec<u16>, pub idx: Vec<[u32; 3]>, pub nrm: Vec<[u16; 2]>, pub uv: Vec<[u16; 2]>, pub col: Vec<u16> }

pub fn decode(d: &[u8]) -> Option<Decoded> {
    let w = |i: usize| d.get(i * 4..i * 4 + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    let (nv, nt, hu, hc, il, ml) = (w(0)?, w(1)?, w(2)? == 1, w(3)? == 1, w(4)?, w(5)?);
    if nt.checked_mul(3)? > il || nv > nt * 3 { return None; }
    let mut mat = Vec::with_capacity(nt);
    for i in 0..ml { let (k, c) = (w(6 + i * 2)?, w(7 + i * 2)?); if mat.len() + c > nt { return None; } mat.resize(mat.len() + c, k as u16); }
    if mat.len() != nt { return None; }
    let mut p = 24 + ml * 8;
    let s = d.get(p..p + il)?;
    let (mut at, mut hw) = (0usize, 0u32);
    let mut idx = Vec::with_capacity(nt);
    for _ in 0..nt { let mut t = [0u32; 3]; for x in &mut t { let (mut v, mut sh) = (0u32, 0); loop { let b = *s.get(at)?; at += 1; v |= ((b & 127) as u32) << sh; sh += 7; if b < 128 || sh > 28 { break; } } *x = hw.checked_sub(v)?; if v == 0 { hw += 1; } if *x as usize >= nv { return None; } } idx.push(t); }
    p += il;
    let mut plane = || -> Option<Vec<u16>> { let b = d.get(p..p + nv * 2)?; p += nv * 2; let mut q = 0i16; Some((0..nv).map(|i| { let z = b[i] as u16 | (b[nv + i] as u16) << 8; q = q.wrapping_add((z >> 1) as i16 ^ -((z & 1) as i16)); q as u16 }).collect()) };
    let (x, y, z) = (plane()?, plane()?, plane()?);
    let (a, b) = (plane()?, plane()?);
    let uv = if hu { let (u, v) = (plane()?, plane()?); u.into_iter().zip(v).map(|(u, v)| [u, v]).collect() } else { vec![] };
    let col = if hc { plane()? } else { vec![] };
    let qt = idx.iter().map(|t| t.map(|i| { let i = i as usize; [x[i], y[i], z[i]] })).collect();
    Some(Decoded { nt, qt, mat, idx, nrm: a.into_iter().zip(b).map(|(a, b)| [a, b]).collect(), uv, col })
}
