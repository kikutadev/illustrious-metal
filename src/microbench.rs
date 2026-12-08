// Same raw FP16 operands for native and MLX. Isolate compute from model loading.
use crate::gpu::Gpu;
use crate::util::{bytes, size};
use anyhow::{bail, ensure, Result};
use metal::{Buffer, MTLSize};
use serde_json::json;
use std::fs;
use std::time::Instant;
pub fn run(a: &[String]) -> Result<()> {
    ensure!(a.len() == 9, "microbench gemm DIR M N K KERNEL OUTPUT");
    if a[2] == "qkv" {
        return qkv(a);
    }
    if a[2] == "attention" {
        return attention(a);
    }
    ensure!(a[2] == "gemm", "microbench operation");
    let m: usize = a[4].parse()?;
    let n: usize = a[5].parse()?;
    let k: usize = a[6].parse()?;
    let fused = a[7].starts_with("ffn_geglu_");
    let split = a[7].starts_with("ffn_geglu_split");
    let down = a[7].starts_with("ffn_down_add");
    let (tm, tn, tk) = match a[7].as_str() {
        "ffn_down_add_m32n64" => (32, 64, 32),
        "ffn_down_add_m32n32" => (32, 32, 32),
        "ffn_down_add_ping32" => (64, 32, 32),
        "ffn_down_add_ping64" => (64, 64, 32),
        "ffn_down_add32" => (64, 32, 32),
        "ffn_down_add64" => (64, 64, 32),
        "ffn_down_add32k16" => (64, 32, 16),
        "ffn_down_add64k16" => (64, 64, 16),
        "ffn_down_add32k64" => (64, 32, 64),
        "ffn_down_add64k64" => (64, 64, 64),
        "ffn_geglu_split64" | "ffn_geglu_split16" => (64, 64, 32),
        "ffn_geglu_split32" => (64, 32, 32),
        "ffn_geglu_vec_n64" => (64, 64, 16),
        "ffn_geglu_vec_m32n64" => (32, 64, 16),
        "ffn_geglu_float" | "ffn_geglu_serp" | "ffn_geglu_2sg" | "ffn_geglu_2sg_half"
        | "ffn_geglu_fused" | "ffn_geglu_vec" => (64, 32, 32),
        "ffn_geglu_vec_k64" => (64, 32, 64),
        "ffn_geglu_vec_m32" => (32, 32, 32),
        "linear_vec_n64k32" | "linear_half_aligned" | "linear_half_fragment64" => (64, 64, 32),
        "linear_vec_2sg_n64k16" | "linear_vec_n64k16" | "linear_half_k16" => (64, 64, 16),
        "linear_half_k64" => (64, 64, 64),
        "linear_vec_n32k32" | "linear_half_m64n32" | "linear_half_m64n32_f16" => (64, 32, 32),
        "linear_half_m32n64" => (32, 64, 16),
        _ => bail!("unknown microbench kernel"),
    };
    ensure!(
        m > 0
            && n > 0
            && k > 0
            && m % tm == 0
            && n % tn == 0
            && k % tk == 0
            && m.max(n).max(k) <= 32768,
        "aligned dimensions"
    );
    let g = Gpu::new(crate::gpu::GpuConfig {
        gpu_timing: true,
        ..Default::default()
    })?;
    let load = |name: &str, len: usize| -> Result<Buffer> {
        let v = fs::read(format!("{}/{name}.f16", a[3]))?;
        ensure!(v.len() == len * 2, "input shape");
        Ok(g.data(&v))
    };
    let x = load("x", m * k)?;
    let w = load("w", n * k * if fused { 2 } else { 1 })?;
    let b = if std::path::Path::new(&format!("{}/b.f16", a[3])).is_file() {
        load("b", n * if fused { 2 } else { 1 })?
    } else {
        g.data(&vec![0u8; n * 2 * if fused { 2 } else { 1 }])
    };
    let half_out = fused || a[7].ends_with("_f16");
    let y = g.alloc(m * n * if half_out { 2 } else { 4 });
    let p = [m, 1, k, n, 1, 1, 0, 1, m, 1, 0].map(|v| v as u32);
    let fp16mid = a[7] == "ffn_geglu_split16";
    let mid = if split {
        Some(g.alloc(m * n * 2 * if fp16mid { 2 } else { 4 }))
    } else {
        None
    };
    let residual = if down {
        let r = fs::read(format!("{}/r.f32", a[3]))?;
        ensure!(r.len() == m * n * 4, "residual size");
        Some(r)
    } else {
        None
    };
    let reset = || {
        if let Some(r) = residual.as_ref() {
            unsafe { std::ptr::copy_nonoverlapping(r.as_ptr(), y.contents().cast::<u8>(), r.len()) }
        }
    };
    let dispatch = || {
        g.run(|cmd| {
            if let Some(mid) = mid.as_ref() {
                let pp = [m, 1, k, n * 2, 1, 1, 0, 1, m, 1, 0].map(|v| v as u32);
                g.encode(
                    cmd,
                    if fp16mid {
                        "project_aligned64"
                    } else if tn == 32 {
                        "linear_half_m64n32"
                    } else {
                        "linear_half_aligned"
                    },
                    &[&x, &w, &b, mid],
                    &pp,
                    size(n * 2 / tn, m / tm),
                    128,
                    true,
                );
                g.encode(
                    cmd,
                    if fp16mid {
                        "geglu_fp16_mid"
                    } else {
                        "geglu_half"
                    },
                    &[mid, &y],
                    &[m as u32, n as u32],
                    size(m * n, 1),
                    256,
                    false,
                );
                return;
            }
            g.encode(
                cmd,
                &a[7],
                &[&x, &w, &b, &y],
                &p,
                size(n / tn, m / tm),
                if a[7] == "linear_vec_2sg_n64k16" || a[7].starts_with("ffn_geglu_2sg") {
                    64
                } else {
                    128
                },
                true,
            )
        })
    };
    for _ in 0..2 {
        reset();
        dispatch()?;
    }
    let mut wall = Vec::new();
    let mut gpu = Vec::new();
    for _ in 0..7 {
        reset();
        let before = g.gpu_elapsed.get();
        let t = Instant::now();
        dispatch()?;
        wall.push(t.elapsed().as_secs_f64());
        gpu.push(g.gpu_elapsed.get() - before);
    }
    g.flush()?;
    let z = if half_out {
        unsafe { std::slice::from_raw_parts(y.contents().cast::<half::f16>(), m * n) }
            .iter()
            .map(|x| x.to_f32())
            .collect::<Vec<_>>()
    } else {
        g.read(&y, m * n)?
    };
    ensure!(z.iter().all(|x| x.is_finite()), "nonfinite output");
    fs::write(format!("{}.f32", a[8]), bytes(&z))?;
    fs::write(
        format!("{}.json", a[8]),
        serde_json::to_vec_pretty(
            &json!({"shape":[m,n,k],"kernel":a[7],"wall_seconds":wall,"gpu_seconds":gpu,"metal_peak_bytes":g.peak_bytes()}),
        )?,
    )?;
    Ok(())
}

fn attention(a: &[String]) -> Result<()> {
    let q: usize = a[4].parse()?;
    let k: usize = a[5].parse()?;
    let c: usize = a[6].parse()?;
    ensure!(
        q > 0 && k > 0 && c > 0 && c % 64 == 0 && q <= 16384 && k <= 16384 && c <= 2048,
        "attention shape"
    );
    use crate::dispatch::{FlashKernel, KvLayout};
    let dense = a[7] == "dense_attention";
    let plan = if dense {
        None
    } else {
        Some(FlashKernel::named(&a[7])?)
    };
    if let Some(plan) = plan {
        plan.validate(q, k, false)?;
    }
    let half_out = plan.map_or(true, |p| p.half_out);
    let qtile = plan.map_or(32, |p| p.query_tile);
    let g = Gpu::new(crate::gpu::GpuConfig {
        queue_depth: 12,
        batch_commands: 4,
        reuse_scratch: a[7] == "dense_attention",
        gpu_timing: true,
        ..Default::default()
    })?;
    let load = |name: &str, len: usize| -> Result<Buffer> {
        let v = fs::read(format!("{}/{name}.f16", a[3]))?;
        ensure!(v.len() == len * 2, "input shape");
        Ok(g.data(&v))
    };
    let qb = load("q", q * c)?;
    let kb = load("k", k * c)?;
    let vb = load("v", k * c)?;
    let y = g.alloc(q * c * if half_out { 2 } else { 4 });
    let chunk = if a[7] == "flash_cross96_exact_out" {
        ensure!(k <= 96, "cross96 key length");
        8192
    } else if a[7] == "flash_cross80_out" {
        ensure!(k <= 80, "cross80 key length");
        8192
    } else {
        std::env::var("ILLUSTRIOUS_BENCH_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512)
    };
    ensure!(chunk > 0 && chunk % qtile == 0, "bench rows alignment");
    let head = plan.is_some_and(|p| p.layout == KvLayout::Heads);
    let kt = g.alloc(if head { k * c * 2 } else { 4 });
    let vt = g.alloc(if head { k * c * 2 } else { 4 });
    let dispatch = || -> Result<()> {
        if a[7] == "dense_attention" {
            g.dense_attn(&qb, &kb, &vb, &y, q, k, c, 1, 512)?;
            return g.flush();
        }
        if head {
            g.pack_attention_kv(&kb, &vb, &kt, &vt, k, c, 1)?;
        }
        let (kk, vv) = if head { (&kt, &vt) } else { (&kb, &vb) };
        let plan = plan.expect("non-dense flash plan");
        g.run_half_flash(plan, [&qb, kk, vv, &y], q, k, c, 1, false, chunk)?;
        g.flush()
    };
    for _ in 0..2 {
        dispatch()?;
    }
    let mut wall = Vec::new();
    let mut gpu = Vec::new();
    for _ in 0..7 {
        let before = g.gpu_elapsed.get();
        let t = Instant::now();
        dispatch()?;
        wall.push(t.elapsed().as_secs_f64());
        gpu.push(g.gpu_elapsed.get() - before);
    }
    g.flush()?;
    let z = if half_out {
        unsafe { std::slice::from_raw_parts(y.contents().cast::<half::f16>(), q * c) }
            .iter()
            .map(|x| x.to_f32())
            .collect::<Vec<_>>()
    } else {
        g.read(&y, q * c)?
    };
    ensure!(z.iter().all(|x| x.is_finite()), "nonfinite output");
    fs::write(format!("{}.f32", a[8]), bytes(&z))?;
    fs::write(
        format!("{}.json", a[8]),
        serde_json::to_vec_pretty(
            &json!({"shape":[q,k,c],"kernel":a[7],"query_chunk":chunk,"wall_seconds":wall,"gpu_seconds":gpu,"metal_peak_bytes":g.peak_bytes()}),
        )?,
    )?;
    Ok(())
}

fn qkv(a: &[String]) -> Result<()> {
    let m: usize = a[4].parse()?;
    let c: usize = a[5].parse()?;
    let k: usize = a[6].parse()?;
    ensure!(
        c == k && c > 0 && c % 64 == 0 && m > 0 && m % 64 == 0 && m <= 32768 && c <= 4096,
        "QKV shape"
    );
    let (tm, tn, tz) = match a[7].as_str() {
        "qkv_head64" => (64, 64, 3),
        "qkv_head_triple32" => (32, 32, 1),
        _ => bail!("QKV kernel"),
    };
    let g = Gpu::new(crate::gpu::GpuConfig {
        gpu_timing: true,
        ..Default::default()
    })?;
    let load = |name: &str, n: usize| -> Result<Buffer> {
        let b = fs::read(format!("{}/{name}.f16", a[3]))?;
        ensure!(b.len() == 2 * n, "QKV operand shape");
        Ok(g.data(&b))
    };
    let x = load("x", m * c)?;
    let qw = load("q", c * c)?;
    let kw = load("k", c * c)?;
    let vw = load("v", c * c)?;
    let q = g.alloc(m * c * 2);
    let kk = g.alloc(m * c * 2);
    let v = g.alloc(m * c * 2);
    let params = [m, 1, c, c, 1, 1, 0, 1, m, 1, 0].map(|v| v as u32);
    let dispatch = || -> Result<()> {
        g.run(|cmd| {
            g.encode(
                cmd,
                &a[7],
                &[&x, &qw, &kw, &vw, &q, &kk, &v],
                &params,
                MTLSize::new((c / tn) as u64, (m / tm) as u64, tz),
                128,
                true,
            )
        })?;
        g.flush()
    };
    for _ in 0..2 {
        dispatch()?;
    }
    let mut wall = Vec::new();
    let mut gpu = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let before = g.gpu_elapsed.get();
        dispatch()?;
        wall.push(t.elapsed().as_secs_f64());
        gpu.push(g.gpu_elapsed.get() - before);
    }
    for (name, b) in [("q", &q), ("k", &kk), ("v", &v)] {
        let raw = unsafe { std::slice::from_raw_parts(b.contents().cast::<u8>(), m * c * 2) };
        fs::write(format!("{}-{name}.f16", a[8]), raw)?;
    }
    fs::write(
        format!("{}.json", a[8]),
        serde_json::to_vec_pretty(
            &json!({"shape":[m,c,k],"kernel":a[7],"wall_seconds":wall,"gpu_seconds":gpu}),
        )?,
    )?;
    Ok(())
}
