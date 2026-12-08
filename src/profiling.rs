use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::Instant;
use serde_json::{json, Value};

thread_local! { static ENABLED: Cell<bool> = const { Cell::new(false) }; }

pub fn enable(value: bool) { ENABLED.set(value); }
pub fn enabled() -> bool { ENABLED.get() }
pub fn start(active: bool) -> Option<Instant> { active.then(Instant::now) }
pub fn elapsed(start: Option<Instant>) -> Option<f64> { start.map(|t| t.elapsed().as_secs_f64() * 1000.0) }

#[derive(Default)]
pub struct Report {
    samples: BTreeMap<String, Vec<f64>>,
}

impl Report {
    pub fn record(&mut self, label: &str, value: Option<f64>) {
        if let Some(value) = value { self.samples.entry(label.into()).or_default().push(value); }
    }

    pub fn json(&self) -> Value {
        self.samples.iter().map(|(label, values)| (label.clone(), stats(values))).collect()
    }
}

fn stats(values: &[f64]) -> Value {
    if values.is_empty() { return json!({"count": 0}); }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 0 { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 } else { sorted[n / 2] };
    json!({"count": n, "median_ms": median, "p95_ms": sorted[(n * 95).div_ceil(100) - 1], "mean_ms": sorted.iter().sum::<f64>() / n as f64})
}

// start/end pairs per stage: 40 shadow layers + raster/fx/post passes fit with room to spare;
// anything beyond is counted in `dropped` and reported in the JSON, never silently ignored
const QUERIES: u32 = 1024;

pub struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    labels: RefCell<Vec<&'static str>>,
    frame: RefCell<BTreeMap<String, f64>>,
    period: f64,
    pub dropped: Cell<u64>,
    dropped_labels: RefCell<BTreeMap<(&'static str, &'static str), u64>>,
}

impl GpuTimer {
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            queries: dev.create_query_set(&wgpu::QuerySetDescriptor { label: Some("profile timestamps"), ty: wgpu::QueryType::Timestamp, count: QUERIES }),
            resolve: dev.create_buffer(&wgpu::BufferDescriptor { label: Some("profile resolve"), size: QUERIES as u64 * 8, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
            readback: dev.create_buffer(&wgpu::BufferDescriptor { label: Some("profile readback"), size: QUERIES as u64 * 8, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false }),
            labels: RefCell::new(Vec::new()), frame: RefCell::new(BTreeMap::new()), period: queue.get_timestamp_period() as f64, dropped: Cell::new(0), dropped_labels: RefCell::new(BTreeMap::new()),
        }
    }

    fn drop(&self, label: &'static str, cause: &'static str) {
        self.dropped.set(self.dropped.get() + 1);
        *self.dropped_labels.borrow_mut().entry((label, cause)).or_default() += 1;
    }

    fn indices(&self, label: &'static str) -> Option<(u32, u32)> {
        let mut labels = self.labels.borrow_mut();
        let index = labels.len() as u32 * 2;
        if index + 1 >= QUERIES { self.drop(label, "query pool full"); return None; }
        labels.push(label);
        Some((index, index + 1))
    }

    pub fn render(&self, label: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (start, end) = self.indices(label)?;
        Some(wgpu::RenderPassTimestampWrites { query_set: &self.queries, beginning_of_pass_write_index: Some(start), end_of_pass_write_index: Some(end) })
    }

    pub fn compute(&self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (start, end) = self.indices(label)?;
        Some(wgpu::ComputePassTimestampWrites { query_set: &self.queries, beginning_of_pass_write_index: Some(start), end_of_pass_write_index: Some(end) })
    }

    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        let count = self.labels.borrow().len() as u32 * 2;
        if count > 0 {
            enc.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
            enc.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, count as u64 * 8);
        }
    }

    pub fn collect(&self, dev: &wgpu::Device) {
        let labels = std::mem::take(&mut *self.labels.borrow_mut());
        if labels.is_empty() { return; }
        let slice = self.readback.slice(..labels.len() as u64 * 16);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
        dev.poll(wgpu::Maintain::Wait);
        if !matches!(rx.recv(), Ok(Ok(()))) {
            for label in &labels { self.drop(label, "timestamp readback failed"); }
            return;
        }
        let data = slice.get_mapped_range();
        let values: &[u64] = bytemuck::cast_slice(&data);
        let mut frame = self.frame.borrow_mut();
        for (i, label) in labels.iter().enumerate() {
            if let Some(ticks) = values[i * 2 + 1].checked_sub(values[i * 2]) {
                *frame.entry((*label).into()).or_default() += ticks as f64 * self.period / 1_000_000.0;
            } else { self.drop(label, "non-monotonic timestamp pair"); }
        }
        drop(data);
        self.readback.unmap();
    }

    pub fn dropped_labels(&self) -> Value {
        let mut by_label: BTreeMap<&'static str, Vec<(&'static str, u64)>> = BTreeMap::new();
        for ((label, cause), n) in self.dropped_labels.borrow().iter() { by_label.entry(label).or_default().push((cause, *n)); }
        by_label.into_iter().map(|(label, causes)| {
            let total = causes.iter().map(|(_, n)| n).sum::<u64>();
            (label.to_string(), json!({"count": total, "causes": causes.iter().map(|(c, n)| json!({"cause": c, "count": n})).collect::<Vec<_>>()}))
        }).collect()
    }

    pub fn take_frame(&self) -> BTreeMap<String, f64> { std::mem::take(&mut *self.frame.borrow_mut()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn summary_uses_median_and_nearest_rank_p95() {
        assert_eq!(stats(&[4.0, 1.0, 2.0, 3.0]), json!({"count":4,"median_ms":2.5,"p95_ms":4.0,"mean_ms":2.5}));
        assert_eq!(stats(&[]), json!({"count":0}));
        assert_eq!(stats(&[7.0])["p95_ms"], 7.0);
        assert_eq!(stats(&(1..=100).map(|x| x as f64).collect::<Vec<_>>())["p95_ms"], 95.0);
    }
    #[test]
    fn disabled_report_does_not_create_samples() {
        let mut report = Report::default();
        report.record("unused", elapsed(start(false)));
        assert_eq!(report.json(), json!({}));
    }
}
