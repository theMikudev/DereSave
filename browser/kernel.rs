//! The browser build has no Cargo dependencies and imports no host functions.
//! All pointers are slices of the single workspace reserved by our worker.
#![allow(clippy::missing_safety_doc)]
#[path = "../text-view/src/bin/context.rs"]
mod context;
#[path = "../text-view/src/permissions.rs"]
mod permissions;
use std::arch::wasm32::*;
use std::slice::{from_raw_parts, from_raw_parts_mut};

#[no_mangle]
pub fn reserve(bytes: usize) -> *mut u8 {
    // One workspace per instance. The worker drops the entire instance on cancellation.
    let layout = std::alloc::Layout::from_size_align(bytes, 16).unwrap();
    unsafe { std::alloc::alloc_zeroed(layout) }
}

#[no_mangle]
pub unsafe fn cues(data: *const u8, size: usize, output: *mut u32, capacity: usize, effects: bool) -> usize {
    let doc = std::str::from_utf8(from_raw_parts(data, size)).unwrap();
    let dst = from_raw_parts_mut(output, capacity * 4);
    if effects {
        let rows = permissions::candidates(doc);
        for (out,r) in dst.chunks_exact_mut(4).zip(&rows) {
            out.copy_from_slice(&[r.start as u32,r.end as u32,r.flags,r.lines as u32]);
        }
        rows.len()
    } else {
        let rows = context::sentences(doc);
        for (out,r) in dst.chunks_exact_mut(4).zip(&rows) {
            out.copy_from_slice(&[r.start as u32,r.end as u32,r.bits,r.section as u32]);
        }
        rows.len()
    }
}

#[inline(always)]
unsafe fn load(a: *const f32) -> v128 { v128_load(a.cast()) }

#[inline(always)]
unsafe fn store(a: *mut f32, v: v128) { v128_store(a.cast(), v) }

#[inline(always)]
unsafe fn madd(x: *const f32, w: [v128;4], acc: &mut [v128;4]) {
    let left = f32x4_splat(*x);
    for j in 0..4 {
        acc[j] = f32x4_add(acc[j], f32x4_mul(left, w[j]));
    }
}

// Input is [tokens, input_channels]. The output-major training matrices are
// transposed once when loading. A 4x16 tile shares each weight across tokens.
#[no_mangle]
pub unsafe fn dense(x: *const f32, w: *const f32, bias: *const f32, y: *mut f32,
                    m: usize, k: usize, n: usize, act: bool) {
    assert!(m % 4 == 0 && n % 16 == 0);
    for j in (0..n).step_by(16) {
        let b = bias.add(j);
        let init = [load(b),load(b.add(4)),load(b.add(8)),load(b.add(12))];
        for i in (0..m).step_by(4) {
            let mut rows = [init;4];
            for t in 0..k {
                let b = w.add(t*n+j);
                let weights = [load(b),load(b.add(4)),load(b.add(8)),load(b.add(12))];
                let a = x.add(i*k+t);
                for r in 0..4 { madd(a.add(r*k), weights, &mut rows[r]); }
            }
            for r in 0..4 {
                for q in 0..4 {store(y.add((i+r)*n+j+q*4), rows[r][q]);}
            }
        }
    }
    if act {
        for v in from_raw_parts_mut(y,m*n) {
            let z = *v;
            *v = z * 0.5 * (1.0 + (0.79788456 * z * (1.0 + 0.044715*z*z)).tanh());
        }
    }
}

#[no_mangle]
pub unsafe fn residual(x: *mut f32, y: *const f32, gamma: *const f32, beta: *const f32, m: usize) {
    let y = from_raw_parts(y,384*m);
    let g = from_raw_parts(gamma,384);
    let b = from_raw_parts(beta,384);
    for (row,other) in from_raw_parts_mut(x,m*384).chunks_exact_mut(384).zip(y.chunks_exact(384)) {
        let mut sum = 0.;
        for j in 0..384 { row[j]+=other[j]; sum+=row[j]; }
        let avg = sum/384.;
        let mut var = 0.;
        for j in 0..384 { let val = row[j]-avg; var+=val*val; }
        let inv = 1. / (var/384. + 1e-12).sqrt();
        for j in 0..384 { row[j]=(row[j]-avg)*inv*g[j]+b[j]; }
    }
}

#[no_mangle]
pub unsafe fn attend(q: *const f32, k: *const f32, v: *const f32, out: *mut f32,
                     bounds: *const u32, count: usize) {
    let spans = from_raw_parts(bounds,count*2);
    let mut scores = [0f32;512];
    for i in 0..count {
        let lo=spans[i*2] as usize;
        let size=spans[i*2+1] as usize;
        assert!(size<=512 && lo+size<=count);
        for h in (0..384).step_by(32) {
            let query = q.add(i*384+h);
            let mut top = f32::NEG_INFINITY;
            for j in 0..size {
                let key = k.add((lo+j)*384+h);
                let mut sum = f32x4_splat(0.);
                for r in (0..32).step_by(4) {
                    sum=f32x4_add(sum,f32x4_mul(load(query.add(r)),load(key.add(r))));
                }
                let s = (f32x4_extract_lane::<0>(sum)+f32x4_extract_lane::<1>(sum)
                      + f32x4_extract_lane::<2>(sum)+f32x4_extract_lane::<3>(sum))*0.176776695;
                top=top.max(s);
                scores[j]=s;
            }
            let mut sum = 0.;
            for val in &mut scores[..size] { *val=(*val-top).exp(); sum+=*val; }
            let mut result = [f32x4_splat(0.);8];
            for j in 0..size {
                let mul = f32x4_splat(scores[j]/sum);
                let value=v.add((lo+j)*384+h);
                for r in 0..8 {result[r]=f32x4_add(result[r], f32x4_mul(mul,load(value.add(r*4))));}
            }
            for r in 0..8 {store(out.add(i*384+h+r*4),result[r]);}
        }
    }
}
