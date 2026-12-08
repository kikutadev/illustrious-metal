//! Shared byte conversion, raw tensor input and process memory metrics.
use anyhow::{ensure, Result};
use metal::MTLSize;
use std::fs;

pub(crate) fn bytes<T>(x: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}
pub(crate) fn size(x: usize, y: usize) -> MTLSize {
    MTLSize::new(x as u64, y as u64, 1)
}
pub(crate) fn rss() -> u64 {
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        r.ru_maxrss as u64
    }
}
// Lifetime physical footprint excludes clean file-backed pages and is not RSS.
pub(crate) fn footprint() -> Option<u64> {
    unsafe {
        let mut r: libc::rusage_info_v4 = std::mem::zeroed();
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut r as *mut libc::rusage_info_v4).cast(),
        ) == 0
        {
            Some(r.ri_lifetime_max_phys_footprint)
        } else {
            None
        }
    }
}
pub(crate) fn raw(path: &str) -> Result<Vec<f32>> {
    let a = fs::read(path)?;
    ensure!(a.len() % 4 == 0, "raw f32");
    Ok(a.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
