use anyhow::{Context, Result as AnyResult};
use metal::{Buffer, Device, MTLResourceOptions};
use rayon::prelude::*;
use std::{
    fs::File,
    io,
    os::unix::fs::FileExt,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
        Arc,
    },
    thread::JoinHandle,
    time::Instant,
};

const CHUNK: usize = 2 * 1024 * 1024;
const MIN_PARALLEL: usize = 8 * 1024 * 1024;

// Persistent workers; slices are disjoint and the caller cannot submit the
// shared Metal buffer until all reads have completed.
pub struct ParallelReader {
    pool: rayon::ThreadPool,
}
impl ParallelReader {
    pub fn new(threads: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Ok(Self {
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?,
        })
    }
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub fn read(&self, file: &File, dst: &mut [u8], offset: u64) -> io::Result<()> {
        if dst.len() < MIN_PARALLEL {
            return file.read_exact_at(dst, offset);
        }
        self.pool.install(|| {
            dst.par_chunks_mut(CHUNK)
                .enumerate()
                .try_for_each(|(i, chunk)| {
                    let at = offset.checked_add((i * CHUNK) as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "offset overflow")
                    })?;
                    file.read_exact_at(chunk, at)
                })
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_reads_removed_from_next_step_trace() {
        let mut p = Prefetch::new(4096);
        p.recording = true;
        assert!(p.get(Source::Checkpoint, 0, 1024).unwrap().is_none());
        let mark = p.trace_len();
        assert!(p.get(Source::Checkpoint, 1024, 2048).unwrap().is_none());
        p.forget_since(mark);
        assert!(p.get(Source::Checkpoint, 3072, 512).unwrap().is_none());
        assert_eq!(
            p.trace,
            vec![
                (Source::Checkpoint, 0, 1024),
                (Source::Checkpoint, 3072, 512)
            ]
        );
    }
    #[test]
    fn prefetch_reorders_with_exact_span_matching_and_stops() {
        let Some(device) = Device::system_default() else {
            return;
        };
        let file = File::open(std::env::current_exe().unwrap()).unwrap();
        let mut p = Prefetch::new(8192);
        p.begin(&file, None, &device, None).unwrap();
        assert!(p.get(Source::Checkpoint, 7, 4096).unwrap().is_none());
        assert!(p.get(Source::Checkpoint, 8199, 4096).unwrap().is_none());
        p.finish().unwrap();
        p.begin(&file, None, &device, None).unwrap();
        assert!(p.get(Source::Checkpoint, 20001, 4096).unwrap().is_none());
        let b = p.get(Source::Checkpoint, 8199, 4096).unwrap().unwrap();
        let mut expected = vec![0u8; 4096];
        file.read_exact_at(&mut expected, 8199).unwrap();
        assert_eq!(
            unsafe { std::slice::from_raw_parts(b.contents().cast::<u8>(), 4096) },
            expected
        );
        assert_eq!(p.skipped, 1);
        assert_eq!(p.hits, 1);
        p.finish().unwrap();
        p.begin(&file, None, &device, None).unwrap();
        p.finish().unwrap(); // cancellation while sender may be blocked
    }
    #[test]
    fn exact_sources_do_not_alias_at_the_same_offset() -> AnyResult<()> {
        use std::io::Write;
        let Some(device) = Device::system_default() else {
            return Ok(());
        };
        let mut base = tempfile::tempfile()?;
        let mut overlay = tempfile::tempfile()?;
        base.write_all(&[0x35; 4096])?;
        overlay.write_all(&[0x91; 4096])?;
        let mut p = Prefetch::new(8192);
        p.begin(&base, Some(&overlay), &device, None)?;
        for source in [Source::Checkpoint, Source::Overlay, Source::Checkpoint] {
            assert!(p.get(source, 0, 4096)?.is_none());
        }
        p.finish()?;
        p.begin(&base, Some(&overlay), &device, None)?;
        for (source, byte) in [
            (Source::Checkpoint, 0x35),
            (Source::Overlay, 0x91),
            (Source::Checkpoint, 0x35),
        ] {
            let b = p.get(source, 0, 4096)?.unwrap();
            assert!(
                unsafe { std::slice::from_raw_parts(b.contents().cast::<u8>(), 4096) }
                    .iter()
                    .all(|&v| v == byte)
            );
        }
        p.finish()?;
        assert_eq!(p.hits, 3);
        Ok(())
    }
    #[test]
    fn reads_disjoint_chunks_and_reports_eof() {
        let path = std::env::current_exe().unwrap();
        let file = File::open(path).unwrap();
        let reader = ParallelReader::new(4).unwrap();
        let size = file.metadata().unwrap().len() as usize;
        // Test a non-page-aligned offset and the small-read fallback.
        let mut expected = vec![0; size.min(65537) - 7];
        file.read_exact_at(&mut expected, 7).unwrap();
        let mut actual = vec![0; expected.len()];
        reader.read(&file, &mut actual, 7).unwrap();
        assert_eq!(actual, expected);
        let mut too_long = vec![0; size.max(MIN_PARALLEL) + 1];
        assert_eq!(
            reader.read(&file, &mut too_long, 1).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Checkpoint,
    Overlay,
}
type Span = (Source, u64, usize);
type Loaded = io::Result<Buffer>;

// Learn only exact file ranges, never tensor semantics. At most budget bytes
// are queued or being loaded by this worker (excluding GPU-owned buffers).
pub struct Prefetch {
    budget: usize,
    trace: Vec<Span>,
    order: Vec<Span>,
    cursor: usize,
    rx: Option<Receiver<Loaded>>,
    worker: Option<JoinHandle<()>>,
    recording: bool,
    pub hits: u64,
    pub bytes: u64,
    pub wait_seconds: f64,
    pub skipped: u64,
    sampled_peak: Arc<AtomicU64>,
}
impl Prefetch {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            trace: Vec::new(),
            order: Vec::new(),
            cursor: 0,
            rx: None,
            worker: None,
            recording: false,
            hits: 0,
            bytes: 0,
            wait_seconds: 0.,
            skipped: 0,
            sampled_peak: Arc::new(AtomicU64::new(0)),
        }
    }
    pub fn begin(
        &mut self,
        file: &File,
        overlay: Option<&File>,
        device: &Device,
        reader: Option<Arc<ParallelReader>>,
    ) -> AnyResult<()> {
        self.finish()?;
        self.recording = true;
        self.order = std::mem::take(&mut self.trace);
        self.cursor = 0;
        let largest = self.order.iter().map(|s| s.2).max().unwrap_or(0);
        if largest == 0 {
            return Ok(());
        }
        // Capacity accounts for the worker's currently allocated buffer too.
        let slots = (self.budget / largest).saturating_sub(1).min(16);
        let (tx, rx) = mpsc::sync_channel(slots);
        let file = file.try_clone()?;
        let overlay = overlay.map(File::try_clone).transpose()?;
        let device = device.clone();
        let order = self.order.clone();
        let peak = self.sampled_peak.clone();
        let worker = std::thread::Builder::new()
            .name("weight-prefetch".into())
            .spawn(move || {
                for (source, offset, len) in order {
                    let loaded = objc::rc::autoreleasepool(|| {
                        let file = match source {
                            Source::Checkpoint => &file,
                            Source::Overlay => overlay.as_ref().ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "missing overlay source",
                                )
                            })?,
                        };
                        let b =
                            device.new_buffer(len as u64, MTLResourceOptions::StorageModeShared);
                        peak.fetch_max(device.current_allocated_size(), Ordering::Relaxed);
                        // This new buffer has no GPU users. Send it only after all CPU writes.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(b.contents().cast::<u8>(), len)
                        };
                        if let Some(ref reader) = reader {
                            reader.read(file, dst, offset)?;
                        } else {
                            file.read_exact_at(dst, offset)?;
                        }
                        Ok(b)
                    });
                    if tx.send(loaded).is_err() {
                        break;
                    }
                }
            })?;
        self.rx = Some(rx);
        self.worker = Some(worker);
        Ok(())
    }
    pub fn get(&mut self, source: Source, offset: u64, len: usize) -> AnyResult<Option<Buffer>> {
        if !self.recording || len > self.budget {
            return Ok(None);
        }
        let span = (source, offset, len);
        self.trace.push(span);
        let Some(rx) = self.rx.as_ref() else {
            return Ok(None);
        };
        let Some(relative) = self.order[self.cursor..].iter().position(|&s| s == span) else {
            return Ok(None);
        };
        let start = Instant::now();
        for i in 0..=relative {
            let result = rx.recv().context("weight prefetch worker ended early")?;
            self.cursor += 1;
            if i == relative {
                self.wait_seconds += start.elapsed().as_secs_f64();
                self.hits += 1;
                self.bytes += len as u64;
                return Ok(Some(result?));
            }
            self.skipped += 1;
            // An unused speculative read must not affect the requested tensor.
            drop(result);
        }
        unreachable!()
    }
    // Cache admission makes all reads performed to build that cached
    // allocation unnecessary on the next step.
    pub fn trace_len(&self) -> usize {
        self.trace.len()
    }
    pub fn forget_since(&mut self, mark: usize) {
        self.trace.truncate(mark);
    }
    pub fn sampled_peak(&self) -> u64 {
        self.sampled_peak.load(Ordering::Relaxed)
    }
    pub fn finish(&mut self) -> AnyResult<()> {
        self.recording = false;
        self.rx.take();
        if let Some(w) = self.worker.take() {
            w.join()
                .map_err(|_| anyhow::anyhow!("weight prefetch worker panicked"))?;
        }
        Ok(())
    }
}
impl Drop for Prefetch {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
