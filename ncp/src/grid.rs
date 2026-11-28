//! Reader of the `.grid` slice files (GridStore format version 3) and the spatial query of the loss.
//! Port of `GridStore::getShared` / `get` and of `NormalGridVolume::query_nearest` (no eviction).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pt {
    pub x: i32,
    pub y: i32,
}

/// Bounding box of the points of `kSpan` consecutive segments of one path.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub path: u32,
    pub begin: u32,
    pub end: u32,
}

pub const K_SPAN: usize = 16;

/// A query result that the loss terms share.
pub struct QueryPaths {
    pub paths: Vec<Arc<Vec<Pt>>>,
    pub spans: Vec<Span>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BucketRange {
    start_x: i32,
    end_x: i32,
    start_y: i32,
    end_y: i32,
    empty: bool,
}

const MAGIC: u32 = 0x5643_4753; // "VCGS"

/// TEST ONLY: slice queries that found their result in the store memo, and that built it.
/// TEST ONLY: slice files opened: count, bytes read, time in ns (read and header check).
pub static PROF_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
pub static PROF_QUERY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub struct GridStore {
    /// The slice file, mapped read-only: the processes of one machine share its pages, and only the pages that are used are loaded.
    data: memmap2::Mmap,
    bounds: (i32, i32, i32, i32), // x, y, width, height
    cell_size: i32,
    grid_w: i32,
    grid_h: i32,
    num_buckets: u32,
    buckets_offset: usize,
    paths_offset: usize,
    buckets: RwLock<HashMap<i32, Arc<Vec<usize>>>>,
    decoded: RwLock<HashMap<usize, Arc<Vec<Pt>>>>,
    memo: RwLock<QueryMemo>,
}

struct QueryMemo {
    entries: [Option<(BucketRange, Arc<QueryPaths>)>; 8],
    next: usize,
}

#[inline]
fn be32(data: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

impl GridStore {
    pub fn open(path: &Path) -> std::io::Result<GridStore> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the grid files are read-only inputs; nothing in this program writes them. A change of a file by another
        // program during the run would change the bytes that this map shows (the same risk as a read at a later time).
        let data = unsafe { memmap2::Mmap::map(&file)? };
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        if data.len() < 11 * 4 {
            return Err(bad("too small for header"));
        }
        if be32(&data, 0) != MAGIC {
            return Err(bad("magic mismatch"));
        }
        let version = be32(&data, 4);
        if version != 3 {
            return Err(bad("only GridStore version 3 is supported"));
        }
        let bounds = (be32(&data, 8) as i32, be32(&data, 12) as i32, be32(&data, 16) as i32, be32(&data, 20) as i32);
        let cell_size = be32(&data, 24) as i32;
        let num_buckets = be32(&data, 28);
        let buckets_offset = be32(&data, 36) as usize;
        let paths_offset = be32(&data, 40) as usize;
        if cell_size <= 0 || bounds.2 < 0 || bounds.3 < 0 {
            return Err(bad("bad cell size or bounds"));
        }
        if buckets_offset + (num_buckets as usize + 1) * 4 > data.len() || paths_offset > data.len() {
            return Err(bad("index out of bounds"));
        }
        let grid_w = ((bounds.2 as i64 + cell_size as i64 - 1) / cell_size as i64) as i32;
        let grid_h = ((bounds.3 as i64 + cell_size as i64 - 1) / cell_size as i64) as i32;
        Ok(GridStore {
            data,
            bounds,
            cell_size,
            grid_w,
            grid_h,
            num_buckets,
            buckets_offset,
            paths_offset,
            buckets: RwLock::new(HashMap::new()),
            decoded: RwLock::new(HashMap::new()),
            memo: RwLock::new(QueryMemo { entries: Default::default(), next: 0 }),
        })
    }

    /// `GridStoreImpl::queryBucketRange` for the rectangle (x, y, w, h).
    fn bucket_range(&self, rx: i32, ry: i32, rw: i32, rh: i32) -> BucketRange {
        let empty = BucketRange { start_x: 0, end_x: -1, start_y: 0, end_y: -1, empty: true };
        if self.grid_w <= 0 || self.grid_h <= 0 {
            return empty;
        }
        // cv::Rect & cv::Rect
        let (bx, by, bw, bh) = self.bounds;
        let x1 = rx.max(bx);
        let y1 = ry.max(by);
        let w = (rx + rw).min(bx + bw) - x1;
        let h = (ry + rh).min(by + bh) - y1;
        if w <= 0 || h <= 0 {
            return empty;
        }
        let mut sx = (x1 - bx) / self.cell_size;
        let mut sy = (y1 - by) / self.cell_size;
        let mut ex = (x1 + w - bx) / self.cell_size;
        let mut ey = (y1 + h - by) / self.cell_size;
        sx = sx.clamp(0, self.grid_w - 1);
        sy = sy.clamp(0, self.grid_h - 1);
        ex = ex.clamp(0, self.grid_w - 1);
        ey = ey.clamp(0, self.grid_h - 1);
        if sx > ex || sy > ey {
            return empty;
        }
        BucketRange { start_x: sx, end_x: ex, start_y: sy, end_y: ey, empty: false }
    }

    fn bucket_offsets(&self, index: i32) -> Arc<Vec<usize>> {
        if let Some(b) = self.buckets.read().unwrap().get(&index) {
            return b.clone();
        }
        assert!((index as u32) < self.num_buckets, "bucket index out of range");
        let bi = self.buckets_offset;
        let start = be32(&self.data, bi + index as usize * 4) as usize;
        let end = be32(&self.data, bi + (index as usize + 1) * 4) as usize;
        assert!(end >= start, "inverted bucket index range");
        let list = bi + (self.num_buckets as usize + 1) * 4;
        let mut v = Vec::with_capacity(end - start);
        for i in start..end {
            v.push(be32(&self.data, list + i * 4) as usize);
        }
        let v = Arc::new(v);
        self.buckets.write().unwrap().entry(index).or_insert(v).clone()
    }

    fn path_points(&self, offset: usize) -> Arc<Vec<Pt>> {
        if let Some(p) = self.decoded.read().unwrap().get(&offset) {
            return p.clone();
        }
        let at = self.paths_offset + offset;
        let mut cur = Pt { x: be32(&self.data, at) as i32, y: be32(&self.data, at + 4) as i32 };
        let n = be32(&self.data, at + 8) as usize;
        let bytes = &self.data[at + 12..at + 12 + n];
        let mut pts = Vec::with_capacity(1 + n / 2);
        pts.push(cur);
        let mut i = 0;
        while i + 1 < n {
            cur.x += bytes[i] as i8 as i32;
            cur.y += bytes[i + 1] as i8 as i32;
            pts.push(cur);
            i += 2;
        }
        let pts = Arc::new(pts);
        self.decoded.write().unwrap().entry(offset).or_insert(pts).clone()
    }

    /// `GridStoreImpl::get`: the paths registered in the buckets of the range, in the order of their file offset.
    fn get(&self, range: &BucketRange) -> Vec<Arc<Vec<Pt>>> {
        if range.empty {
            return Vec::new();
        }
        let mut ids: Vec<usize> = Vec::new();
        for y in range.start_y..=range.end_y {
            for x in range.start_x..=range.end_x {
                let b = self.bucket_offsets(y * self.grid_w + x);
                ids.extend_from_slice(&b);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter().map(|o| self.path_points(o)).collect()
    }

    fn make_query_paths(&self, range: &BucketRange) -> Arc<QueryPaths> {
        let paths = self.get(range);
        let mut num_spans = 0;
        for p in &paths {
            if p.len() >= 2 {
                num_spans += (p.len() - 1 + K_SPAN - 1) / K_SPAN;
            }
        }
        let mut spans = Vec::with_capacity(num_spans);
        for (path_idx, path) in paths.iter().enumerate() {
            let mut begin = 0;
            while begin + 1 < path.len() {
                let end = (begin + K_SPAN).min(path.len() - 1);
                let (mut min_x, mut max_x, mut min_y, mut max_y) = (path[begin].x, path[begin].x, path[begin].y, path[begin].y);
                for p in &path[begin + 1..=end] {
                    min_x = min_x.min(p.x);
                    max_x = max_x.max(p.x);
                    min_y = min_y.min(p.y);
                    max_y = max_y.max(p.y);
                }
                spans.push(Span { min_x: min_x as f32, min_y: min_y as f32, max_x: max_x as f32, max_y: max_y as f32, path: path_idx as u32, begin: begin as u32, end: end as u32 });
                begin += K_SPAN;
            }
        }
        Arc::new(QueryPaths { paths, spans })
    }

    /// `GridStore::getShared(center, radius)`.
    pub fn get_shared(&self, center: (f32, f32), radius: f32) -> Arc<QueryPaths> {
        let x = (center.0 - radius) as i32;
        let y = (center.1 - radius) as i32;
        let size = (radius * 2.0) as i32;
        let range = self.bucket_range(x, y, size, size);
        {
            let memo = self.memo.read().unwrap();
            for e in memo.entries.iter().flatten() {
                if e.0.empty == range.empty && (range.empty || e.0 == range) {
                    PROF_QUERY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return e.1.clone();
                }
            }
        }
        PROF_QUERY[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let result = self.make_query_paths(&range);
        let mut memo = self.memo.write().unwrap();
        let next = memo.next;
        memo.entries[next] = Some((range, result.clone()));
        memo.next = (next + 1) % memo.entries.len();
        result
    }
}

/// The folder of slice files: `xy/`, `xz/`, `yz/` with one `%06d.grid` per slice. Keeps every opened slice.
pub struct NormalGridVolume {
    base: PathBuf,
    pub coordinate_scale: f64,
    sparse_volume: i32,
    cache: RwLock<HashMap<(i32, i32), Option<Arc<GridStore>>>>,
}

const PLANE_DIRS: [&str; 3] = ["xy", "xz", "yz"];

impl NormalGridVolume {
    /// `sparse_volume` is the `sparse-volume` value of the folder's metadata.json (1 for the published grids).
    pub fn new(base: &Path, sparse_volume: i32) -> NormalGridVolume {
        NormalGridVolume { base: base.to_path_buf(), coordinate_scale: 1.0, sparse_volume: sparse_volume.max(1), cache: RwLock::new(HashMap::new()) }
    }

    /// The index of the slice nearest to the point on the given plane (arithmetic only, no lookup).
    #[inline]
    pub fn nearest_slice_index(&self, point: [f32; 3], plane_idx: i32) -> Option<i32> {
        let coord: f32 = match plane_idx {
            0 => (point[2] as f64 * self.coordinate_scale) as f32,
            1 => (point[1] as f64 * self.coordinate_scale) as f32,
            2 => (point[0] as f64 * self.coordinate_scale) as f32,
            _ => return None,
        };
        Some(((coord / self.sparse_volume as f32).round() as i32) * self.sparse_volume)
    }

    /// `NormalGridVolume::query_nearest`: the slice nearest to the point on the given plane.
    pub fn query_nearest(&self, point: [f32; 3], plane_idx: i32) -> Option<Arc<GridStore>> {
        let slice_idx = self.nearest_slice_index(point, plane_idx)?;
        self.get_grid(plane_idx, slice_idx)
    }

    pub fn get_grid(&self, plane_idx: i32, slice_idx: i32) -> Option<Arc<GridStore>> {
        if let Some(hit) = self.cache.read().unwrap().get(&(plane_idx, slice_idx)) {
            return hit.clone();
        }
        let path = self.base.join(PLANE_DIRS[plane_idx as usize]).join(format!("{:06}.grid", slice_idx));
        let t_open = std::time::Instant::now();
        let store = GridStore::open(&path).ok().map(Arc::new);
        if let Some(s) = &store {
            PROF_OPEN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PROF_OPEN[1].fetch_add(s.data.len() as u64, std::sync::atomic::Ordering::Relaxed);
            PROF_OPEN[2].fetch_add(t_open.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let mut cache = self.cache.write().unwrap();
        cache.entry((plane_idx, slice_idx)).or_insert(store).clone()
    }

    /// The slices asked so far, as (plane folder, slice index, file exists).
    pub fn asked(&self) -> Vec<(&'static str, i32, bool)> {
        let mut v: Vec<(&'static str, i32, bool)> = self.cache.read().unwrap().iter().map(|(k, s)| (PLANE_DIRS[k.0 as usize], k.1, s.is_some())).collect();
        v.sort();
        v
    }

    pub fn slices_open(&self) -> usize {
        self.cache.read().unwrap().values().filter(|v| v.is_some()).count()
    }
}
