//! Core of `quetzalli pack`. Compiled to WebAssembly it runs in Node, in the packing page and inside
//! every exported file. The interface is a handful of C functions, so no binding generator is needed.
pub mod bvh;
pub mod codec;
pub mod glb;

use std::cell::RefCell;
thread_local!(static OUT: RefCell<Vec<Vec<u8>>> = const { RefCell::new(vec![]) });
fn put(v: Vec<Vec<u8>>) { OUT.with(|o| *o.borrow_mut() = v) }

/// glb -> [json, geometry, image 0, image 1, ...]
pub fn pack(data: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let s = glb::read(data)?;
    let (i, g) = codec::encode(&s.mesh, s.materials.len());
    if i.nt == 0 { return Err("the file has no visible triangles".into()); }
    let mut ms = s.materials;
    for (m, r) in ms.iter_mut().zip(&i.uv) { m["uvRange"] = serde_json::json!(r); }
    let j = serde_json::json!({ "version": 1, "lo": i.lo, "step": i.step, "vertices": i.nv, "triangles": i.nt, "materials": ms, "images": s.images.iter().map(|x| x.0.clone()).collect::<Vec<_>>() });
    let mut o = vec![j.to_string().into_bytes(), g];
    o.extend(s.images.into_iter().map(|x| x.1));
    Ok(o)
}

/// geometry -> [nodes, triangles, attributes]; attributes hold 3 normals, 3 uv and 3 colours per
/// triangle, the last two only when present.
pub fn load(geo: &[u8], lo: [f32; 3], step: f32) -> Option<Vec<Vec<u8>>> {
    let d = codec::decode(geo)?;
    let s = bvh::Scene8::new(&d.qt, &d.mat, lo, step);
    let mut a: Vec<u32> = Vec::with_capacity(d.nt * 8);
    for &i in &s.ids {
        let t = d.idx[i as usize].map(|x| x as usize);
        for k in t { a.push(d.nrm[k][0] as u32 | (d.nrm[k][1] as u32) << 16); }
        if !d.uv.is_empty() { for k in t { a.push(d.uv[k][0] as u32 | (d.uv[k][1] as u32) << 16); } }
        if !d.col.is_empty() { a.push(d.col[t[0]] as u32 | (d.col[t[1]] as u32) << 16); a.push(d.col[t[2]] as u32); }
    }
    Some(vec![bytemuck::cast_slice(&s.nodes).to_vec(), bytemuck::cast_slice(&s.tris).to_vec(), bytemuck::cast_slice(&a).to_vec()])
}

#[no_mangle]
pub extern "C" fn qz_alloc(n: usize) -> *mut u8 { Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut u8 }
/// # Safety
/// `p` and `n` must come from `qz_alloc`.
#[no_mangle]
pub unsafe extern "C" fn qz_free(p: *mut u8, n: usize) { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n))) }
/// Returns the number of outputs, or 0 with an error message in output 0.
/// # Safety
/// `p` and `n` must describe a live allocation.
#[no_mangle]
pub unsafe extern "C" fn qz_pack(p: *const u8, n: usize) -> usize {
    match pack(std::slice::from_raw_parts(p, n)) { Ok(v) => { let k = v.len(); put(v); k } Err(e) => { put(vec![e.into_bytes()]); 0 } }
}
/// # Safety
/// `p` and `n` must describe a live allocation.
#[no_mangle]
pub unsafe extern "C" fn qz_load(p: *const u8, n: usize, x: f32, y: f32, z: f32, step: f32) -> usize {
    match load(std::slice::from_raw_parts(p, n), [x, y, z], step) { Some(v) => { put(v); 3 } None => { put(vec![b"corrupt geometry".to_vec()]); 0 } }
}
#[no_mangle]
pub extern "C" fn qz_ptr(i: usize) -> *const u8 { OUT.with(|o| o.borrow().get(i).map_or(std::ptr::null(), |v| v.as_ptr())) }
#[no_mangle]
pub extern "C" fn qz_len(i: usize) -> usize { OUT.with(|o| o.borrow().get(i).map_or(0, |v| v.len())) }
#[no_mangle]
pub extern "C" fn qz_clear() { put(vec![]) }
