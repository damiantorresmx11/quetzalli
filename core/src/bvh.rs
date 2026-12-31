//! Quantised 8-wide BVH after Ylitie, Karras and Laine (HPG 2017).
//! 80-byte nodes with 8-bit child boxes, 20-byte triangles with 16-bit vertices on a shared grid.
//! Neighbours that share a vertex share its quantised position, so the surface stays watertight.

pub type V3 = [f32; 3];
#[inline(always)] pub fn sub(a: V3, b: V3) -> V3 { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
#[inline(always)] pub fn add(a: V3, b: V3) -> V3 { [a[0]+b[0], a[1]+b[1], a[2]+b[2]] }
#[inline(always)] pub fn mul(a: V3, s: f32) -> V3 { [a[0]*s, a[1]*s, a[2]*s] }
#[inline(always)] pub fn dot(a: V3, b: V3) -> f32 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
#[inline(always)] pub fn cross(a: V3, b: V3) -> V3 { [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }
#[inline(always)] pub fn norm(a: V3) -> V3 { mul(a, 1.0/dot(a,a).sqrt().max(1e-20)) }

#[derive(Clone, Copy)]
pub struct Aabb { pub lo: V3, pub hi: V3 }
impl Aabb {
    pub const EMPTY: Aabb = Aabb { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3] };
    #[inline(always)] pub fn grow(&mut self, p: V3) { for k in 0..3 { self.lo[k] = self.lo[k].min(p[k]); self.hi[k] = self.hi[k].max(p[k]); } }
    #[inline(always)] pub fn join(&mut self, b: &Aabb) { for k in 0..3 { self.lo[k] = self.lo[k].min(b.lo[k]); self.hi[k] = self.hi[k].max(b.hi[k]); } }
    #[inline(always)] pub fn area(&self) -> f32 { let d = sub(self.hi, self.lo); if d[0] < 0.0 { 0.0 } else { d[0]*d[1]+d[1]*d[2]+d[2]*d[0] } }
}

pub enum Bin { Leaf { b: Aabb, start: u32, n: u32 }, Node { b: Aabb, l: Box<Bin>, r: Box<Bin> } }
impl Bin { pub fn b(&self) -> &Aabb { match self { Bin::Leaf { b, .. } | Bin::Node { b, .. } => b } } }

#[derive(Clone, Copy)]
pub struct Ref { pub b: Aabb, pub id: u32 }

const BINS: usize = 16;
fn split(refs: &mut [Ref], start: u32, max_leaf: usize) -> Bin {
    let (mut b, mut c) = (Aabb::EMPTY, Aabb::EMPTY);
    for r in refs.iter() { b.join(&r.b); c.grow(mul(add(r.b.lo, r.b.hi), 0.5)); }
    let n = refs.len();
    if n <= max_leaf { return Bin::Leaf { b, start, n: n as u32 }; }
    let mut best = (f32::INFINITY, 0usize, 0usize);
    for ax in 0..3 {
        let w = c.hi[ax] - c.lo[ax];
        if w <= 0.0 { continue; }
        let k = BINS as f32 * 0.9999 / w;
        let mut bb = [Aabb::EMPTY; BINS];
        let mut cn = [0u32; BINS];
        for r in refs.iter() { let i = (((r.b.lo[ax] + r.b.hi[ax]) * 0.5 - c.lo[ax]) * k) as usize; let i = i.min(BINS-1); bb[i].join(&r.b); cn[i] += 1; }
        let mut ra = [0.0f32; BINS];
        let (mut a, mut m) = (Aabb::EMPTY, 0u32);
        for i in (1..BINS).rev() { a.join(&bb[i]); m += cn[i]; ra[i] = a.area() * m as f32; }
        let (mut a, mut m) = (Aabb::EMPTY, 0u32);
        for i in 0..BINS-1 { a.join(&bb[i]); m += cn[i]; let s = a.area() * m as f32 + ra[i+1]; if m > 0 && (m as usize) < n && s < best.0 { best = (s, ax, i); } }
    }
    let mid = if best.0.is_finite() {
        let (_, ax, i) = best;
        let k = BINS as f32 * 0.9999 / (c.hi[ax] - c.lo[ax]);
        let (mut l, mut r) = (0usize, n);
        while l < r { let q = ((((refs[l].b.lo[ax] + refs[l].b.hi[ax]) * 0.5 - c.lo[ax]) * k) as usize).min(BINS-1); if q <= i { l += 1 } else { r -= 1; refs.swap(l, r) } }
        l
    } else { n / 2 };
    let (x, y) = refs.split_at_mut(mid);
    let (l, r) = (split(x, start, max_leaf), split(y, start + mid as u32, max_leaf));
    Bin::Node { b, l: Box::new(l), r: Box::new(r) }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Node8 {
    pub p: V3,
    pub e: [i8; 3], pub pad: u8,
    pub child: u32, pub tri: u32,
    pub meta: [u8; 8],              // 0 empty, 0x80|i inner child i, n<<5|offset leaf
    pub lo: [[u8; 8]; 3],
    pub hi: [[u8; 8]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QTri { pub v: [[u16; 3]; 3], pub mat: u16 }
pub struct Scene8 { pub nodes: Vec<Node8>, pub tris: Vec<QTri>, pub ids: Vec<u32>, pub lo: V3, pub step: f32 }

impl Scene8 {
    pub fn vert(&self, t: &QTri, k: usize) -> V3 { grid(self.lo, self.step, t.v[k]) }

    /// `qt` holds quantised corners; `ids` maps the final triangle order back to the input.
    pub fn new(qt: &[[[u16; 3]; 3]], mat: &[u16], lo: V3, step: f32) -> Scene8 {
        let n = qt.len();
        let mut s = Scene8 { nodes: vec![], tris: Vec::with_capacity(n), ids: Vec::with_capacity(n), lo, step };
        let mut refs: Vec<Ref> = qt.iter().enumerate().map(|(i, t)| { let mut b = Aabb::EMPTY; for p in t { b.grow(grid(lo, step, *p)) } Ref { b, id: i as u32 } }).collect();
        let root = split(&mut refs, 0, 3);
        let order: Vec<u32> = refs.iter().map(|r| r.id).collect();
        drop(refs);
        let root = if let Bin::Leaf { b, .. } = &root { let b = *b; Bin::Node { b, l: Box::new(root), r: Box::new(Bin::Leaf { b: Aabb::EMPTY, start: 0, n: 0 }) } } else { root };
        s.nodes.push(bytemuck::Zeroable::zeroed());
        s.emit(&root, 0, &order, qt);
        for (t, &i) in s.tris.iter_mut().zip(&s.ids) { t.mat = mat[i as usize]; }
        s
    }

    fn emit(&mut self, n: &Bin, slot: usize, order: &[u32], qt: &[[[u16; 3]; 3]]) {
        let Bin::Node { b, l, r } = n else { unreachable!() };
        let mut ch: Vec<&Bin> = vec![l, r];
        // open the largest inner child until the node is full
        while ch.len() < 8 {
            let Some((i, _)) = ch.iter().enumerate().filter(|(_, c)| matches!(c, Bin::Node { .. })).max_by(|a, b| a.1.b().area().total_cmp(&b.1.b().area())) else { break };
            let Bin::Node { l, r, .. } = ch[i] else { unreachable!() };
            ch[i] = l; ch.push(r);
        }
        ch.retain(|c| !matches!(c, Bin::Leaf { n: 0, .. }));
        let mut o: Node8 = bytemuck::Zeroable::zeroed();
        o.p = b.lo;
        let mut sc = [0.0f32; 3];
        for k in 0..3 { let w = (b.hi[k] - b.lo[k]).max(1e-20); let mut e = (w / 255.0).log2().ceil() as i32; while 2f32.powi(e) * 255.0 < w * 1.0000002 { e += 1 } o.e[k] = e.clamp(-126, 127) as i8; sc[k] = 2f32.powi(o.e[k] as i32); }
        o.child = self.nodes.len() as u32;
        o.tri = self.tris.len() as u32;
        let inner = ch.iter().filter(|c| matches!(c, Bin::Node { .. })).count();
        self.nodes.resize(self.nodes.len() + inner, bytemuck::Zeroable::zeroed());
        let (mut ci, mut to) = (0u32, 0u32);
        let mut todo = vec![];
        for (i, c) in ch.iter().enumerate() {
            let cb = c.b();
            for k in 0..3 {
                let mut a = ((cb.lo[k] - o.p[k]) / sc[k]).floor().clamp(0.0, 255.0) as i32;
                let mut z = ((cb.hi[k] - o.p[k]) / sc[k]).ceil().clamp(0.0, 255.0) as i32;
                while a > 0 && o.p[k] + a as f32 * sc[k] > cb.lo[k] { a -= 1 }
                while z < 255 && o.p[k] + (z as f32) * sc[k] < cb.hi[k] { z += 1 }
                o.lo[k][i] = a as u8; o.hi[k][i] = z as u8;
            }
            match c {
                Bin::Node { .. } => { o.meta[i] = 0x80 | ci as u8; todo.push((*c, (o.child + ci) as usize)); ci += 1; }
                Bin::Leaf { start, n, .. } => {
                    o.meta[i] = (*n as u8) << 5 | to as u8; to += n;
                    for j in *start..*start + *n { let id = order[j as usize]; self.tris.push(QTri { v: qt[id as usize], mat: 0 }); self.ids.push(id); }
                }
            }
        }
        self.nodes[slot] = o;
        for (c, i) in todo { self.emit(c, i, order, qt); }
    }

    /// Closest hit: (t, triangle, u, v)
    pub fn trace(&self, o: V3, d: V3, tmax: f32, any: bool) -> (f32, u32, f32, f32) {
        let id: V3 = std::array::from_fn(|k| 1.0 / if d[k].abs() < 1e-12 { 1e-12f32.copysign(d[k]) } else { d[k] });
        let mut hit = (tmax, u32::MAX, 0.0, 0.0);
        let mut st = [(0u32, 0.0f32); 96];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (ni, tn) = st[sp];
            if tn > hit.0 { continue; }
            let n = &self.nodes[ni as usize];
            let mut near = [f32::INFINITY; 8];
            let (mut t0, mut t1) = ([0.0f32; 8], [hit.0; 8]);
            for k in 0..3 {
                let s = f32::from_bits(((n.e[k] as i32 + 127) as u32) << 23) * id[k];
                let b = (n.p[k] - o[k]) * id[k];
                let (a, z) = if id[k] >= 0.0 { (&n.lo[k], &n.hi[k]) } else { (&n.hi[k], &n.lo[k]) };
                for i in 0..8 { t0[i] = t0[i].max(a[i] as f32 * s + b); t1[i] = t1[i].min((z[i] as f32 * s + b) * 1.0000004); }
            }
            let base = sp;
            for i in 0..8 { if n.meta[i] != 0 && t0[i] <= t1[i] { near[i] = t0[i]; } }
            for i in 0..8 {
                if near[i] == f32::INFINITY { continue; }
                let m = n.meta[i];
                if m & 0x80 != 0 {
                    // insertion sort, nearest child on top
                    let mut j = sp;
                    while j > base && st[j-1].1 < near[i] { st[j] = st[j-1]; j -= 1; }
                    st[j] = (n.child + (m & 0x7f) as u32, near[i]); sp += 1;
                } else {
                    let f = n.tri + (m & 31) as u32;
                    for ti in f..f + (m >> 5) as u32 {
                        let t = &self.tris[ti as usize];
                        if let Some((t, u, v)) = tri(o, d, self.vert(t, 0), self.vert(t, 1), self.vert(t, 2), hit.0) { hit = (t, ti, u, v); if any { return hit; } }
                    }
                }
            }
        }
        hit
    }
}

#[inline(always)] pub fn grid(lo: V3, step: f32, q: [u16; 3]) -> V3 { [lo[0] + q[0] as f32 * step, lo[1] + q[1] as f32 * step, lo[2] + q[2] as f32 * step] }

#[inline(always)]
pub fn tri(o: V3, d: V3, a: V3, b: V3, c: V3, tmax: f32) -> Option<(f32, f32, f32)> {
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 { return None; }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) { return None; }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 { return None; }
    let t = dot(e2, q) * inv;
    if t > 1e-5 && t < tmax { Some((t, u, v)) } else { None }
}

