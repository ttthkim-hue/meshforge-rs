use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 { pub x: f32, pub y: f32, pub z: f32 }

impl Vec3 {
    #[inline] pub fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline] pub fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] pub fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] pub fn scale(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] pub fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline] pub fn len_sq(self) -> f32 { self.dot(self) }
    #[inline] pub fn len(self) -> f32 { self.len_sq().sqrt() }
    #[inline] pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-12 { self.scale(1.0 / l) } else { Self::new(0.0, 0.0, 1.0) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tri { pub a: usize, pub b: usize, pub c: usize }

#[derive(Clone, Copy, Debug)]
pub struct Quad { pub a: usize, pub b: usize, pub c: usize, pub d: usize }

#[derive(Clone)]
pub struct Mesh {
    pub verts: Vec<Vec3>,
    pub colors: Vec<Vec3>,
    pub pbr_mr: Vec<[f32; 2]>, // [metallic, roughness]
    pub tris: Vec<Tri>,
    pub uvs: Vec<[f32; 2]>,
    pub tri_uvs: Vec<[usize; 3]>,
    pub tri_mat_ids: Vec<usize>,
}

pub fn compute_smooth_vertex_normals(mesh: &Mesh) -> Vec<Vec3> {
    let mut acc = vec![Vec3::default(); mesh.verts.len()];
    for t in &mesh.tris {
        let va = mesh.verts[t.a];
        let vb = mesh.verts[t.b];
        let vc = mesh.verts[t.c];
        let fnrm = vb.sub(va).cross(vc.sub(va));
        acc[t.a] = acc[t.a].add(fnrm);
        acc[t.b] = acc[t.b].add(fnrm);
        acc[t.c] = acc[t.c].add(fnrm);
    }
    acc.into_iter().map(|n| n.normalize()).collect()
}

pub fn compact_vertices(src: Mesh) -> Mesh {
    let mut used = vec![usize::MAX; src.verts.len()];
    let mut verts = Vec::with_capacity(src.verts.len());
    let mut colors = Vec::with_capacity(src.colors.len());
    let mut pbr_mr = Vec::with_capacity(src.pbr_mr.len());
    let mut tris = Vec::with_capacity(src.tris.len());
    for t in src.tris {
        let mut idx = [t.a, t.b, t.c];
        for v in &mut idx {
            if used[*v] == usize::MAX {
                used[*v] = verts.len();
                verts.push(src.verts[*v]);
                colors.push(src.colors[*v]);
                pbr_mr.push(src.pbr_mr.get(*v).copied().unwrap_or([0.15, 0.55]));
            }
            *v = used[*v];
        }
        tris.push(Tri { a: idx[0], b: idx[1], c: idx[2] });
    }
    Mesh { verts, colors, pbr_mr, tris, uvs: src.uvs, tri_uvs: src.tri_uvs, tri_mat_ids: src.tri_mat_ids }
}

pub fn generate_messy_ai_mesh(grid_n: usize) -> Mesh {
    let mut verts = Vec::with_capacity(grid_n * grid_n * 6 + 1000);
    let mut colors = Vec::with_capacity(grid_n * grid_n * 6 + 1000);
    let mut pbr_mr = Vec::with_capacity(grid_n * grid_n * 6 + 1000);
    let mut tris = Vec::with_capacity(grid_n * grid_n * 12 + 600);

    let faces: [(Vec3, Vec3, Vec3, Vec3, f32, f32); 6] = [
        (Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.84, 0.34, 0.24), 0.75, 0.28),
        (Vec3::new(0.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.24, 0.54, 0.84), 0.85, 0.22),
        (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.28, 0.78, 0.44), 0.20, 0.65),
        (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.86, 0.74, 0.22), 0.90, 0.18),
        (Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.68, 0.34, 0.80), 0.35, 0.50),
        (Vec3::new(0.0, -1.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.32, 0.74, 0.80), 0.60, 0.38),
    ];

    for (n, u, v, base_col, met, rgh) in faces {
        let base_idx = verts.len();
        for j in 0..=grid_n {
            for i in 0..=grid_n {
                let fu = (i as f32 / grid_n as f32) * 2.0 - 1.0;
                let fv = (j as f32 / grid_n as f32) * 2.0 - 1.0;
                let rib = 0.022 * (fu * 12.0).sin() * (fv * 12.0).cos();
                let p = n.scale(1.0 + rib).add(u.scale(fu)).add(v.scale(fv));
                verts.push(p);
                colors.push(Vec3::new(
                    (base_col.x + 0.12 * (fu * 8.0).sin()).clamp(0.0, 1.0),
                    (base_col.y + 0.12 * (fv * 8.0).cos()).clamp(0.0, 1.0),
                    base_col.z,
                ));
                let m = (met + 0.10 * (fu * 6.0).cos()).clamp(0.0, 1.0);
                let r = (rgh + 0.12 * (fv * 6.0).sin()).clamp(0.05, 0.95);
                pbr_mr.push([m, r]);
            }
        }
        let stride = grid_n + 1;
        for j in 0..grid_n {
            for i in 0..grid_n {
                let a = base_idx + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                tris.push(Tri { a, b, c: d });
                tris.push(Tri { a, b: d, c });
            }
        }
    }

    for k in 0..250usize {
        let off = 3.0 + (k as f32) * 0.04;
        let idx = verts.len();
        verts.push(Vec3::new(off, 0.0, 0.0));
        verts.push(Vec3::new(off + 0.01, 0.01, 0.0));
        verts.push(Vec3::new(off, 0.01, 0.01));
        colors.extend_from_slice(&[Vec3::new(1.0, 0.0, 1.0); 3]);
        pbr_mr.extend_from_slice(&[[0.0, 1.0]; 3]);
        tris.push(Tri { a: idx, b: idx + 1, c: idx + 2 });
    }
    for k in 0..200usize {
        tris.push(Tri { a: k, b: k, c: k + 1 });
    }

    Mesh { verts, colors, pbr_mr, tris, uvs: Vec::new(), tri_uvs: Vec::new(), tri_mat_ids: Vec::new() }
}

pub fn load_obj(path: &Path) -> Result<Mesh, String> {
    let f = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let rdr = BufReader::new(f);
    let mut verts = Vec::new();
    let mut colors = Vec::new();
    let mut pbr_mr = Vec::new();
    let mut tris = Vec::new();
    for line in rdr.lines().map_while(Result::ok) {
        let s = line.trim();
        if let Some(rest) = s.strip_prefix("v ") {
            let p: Vec<f32> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if p.len() >= 3 {
                verts.push(Vec3::new(p[0], p[1], p[2]));
                if p.len() >= 6 { colors.push(Vec3::new(p[3], p[4], p[5])); }
                else { colors.push(Vec3::new(0.75, 0.76, 0.80)); }
                pbr_mr.push([0.25, 0.45]);
            }
        } else if let Some(rest) = s.strip_prefix("f ") {
            let idx: Vec<usize> = rest
                .split_whitespace()
                .filter_map(|tok| tok.split('/').next()?.parse::<usize>().ok())
                .map(|v| v.saturating_sub(1))
                .collect();
            if idx.len() >= 3 {
                for k in 1..(idx.len() - 1) {
                    tris.push(Tri { a: idx[0], b: idx[k], c: idx[k + 1] });
                }
            }
        }
    }
    Ok(Mesh { verts, colors, pbr_mr, tris, uvs: Vec::new(), tri_uvs: Vec::new(), tri_mat_ids: Vec::new() })
}

// v0.9.5: Repair mesh preserving 100% per-corner UVs + per-triangle material IDs + spatial-aware shard pruning!
pub fn repair_mesh(src: &Mesh, weld_eps: f32) -> (Mesh, usize, usize, usize) {
    let inv = 1.0 / weld_eps.max(1e-6);
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(src.verts.len());
    let mut verts: Vec<Vec3> = Vec::with_capacity(src.verts.len());
    let mut colors: Vec<Vec3> = Vec::with_capacity(src.verts.len());
    let mut pbr_mr: Vec<[f32; 2]> = Vec::with_capacity(src.verts.len());
    let mut remap = vec![0usize; src.verts.len()];

    for (i, &v) in src.verts.iter().enumerate() {
        let key = ((v.x * inv).round() as i64, (v.y * inv).round() as i64, (v.z * inv).round() as i64);
        let id = *map.entry(key).or_insert_with(|| {
            let nid = verts.len();
            verts.push(v);
            colors.push(src.colors[i]);
            pbr_mr.push(src.pbr_mr.get(i).copied().unwrap_or([0.2, 0.5]));
            nid
        });
        remap[i] = id;
    }

    let has_uvs = !src.uvs.is_empty() && src.tri_uvs.len() == src.tris.len();
    let has_mats = src.tri_mat_ids.len() == src.tris.len();
    let mut clean_tris = Vec::with_capacity(src.tris.len());
    let mut clean_tri_uvs = if has_uvs { Vec::with_capacity(src.tris.len()) } else { Vec::new() };
    let mut clean_tri_mats = if has_mats { Vec::with_capacity(src.tris.len()) } else { Vec::new() };
    let mut seen_tris: HashSet<(usize, usize, usize)> = HashSet::with_capacity(src.tris.len());
    let mut removed_degen = 0usize;

    for (ti, t) in src.tris.iter().enumerate() {
        let (a, b, c) = (remap[t.a], remap[t.b], remap[t.c]);
        if a == b || b == c || a == c { removed_degen += 1; continue; }
        let area2 = verts[b].sub(verts[a]).cross(verts[c].sub(verts[a])).len_sq();
        if area2 < 1e-14 { removed_degen += 1; continue; }
        let mut s = [a, b, c];
        s.sort_unstable();
        if seen_tris.insert((s[0], s[1], s[2])) {
            clean_tris.push(Tri { a, b, c });
            if has_uvs { clean_tri_uvs.push(src.tri_uvs[ti]); }
            if has_mats { clean_tri_mats.push(src.tri_mat_ids[ti]); }
        } else {
            removed_degen += 1;
        }
    }

    let mut parent: Vec<usize> = (0..verts.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
        x
    }
    for t in &clean_tris {
        let ra = find(&mut parent, t.a);
        let rb = find(&mut parent, t.b);
        let rc = find(&mut parent, t.c);
        if ra != rb { parent[rb] = ra; }
        if ra != rc { parent[rc] = ra; }
    }

    let mut comp_counts: HashMap<usize, usize> = HashMap::new();
    let mut comp_bbox: HashMap<usize, (Vec3, Vec3)> = HashMap::new();
    let mut g_min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut g_max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for t in &clean_tris {
        let r = find(&mut parent, t.a);
        *comp_counts.entry(r).or_insert(0) += 1;
        let entry = comp_bbox.entry(r).or_insert((
            Vec3::new(f32::MAX, f32::MAX, f32::MAX),
            Vec3::new(f32::MIN, f32::MIN, f32::MIN),
        ));
        for vi in [t.a, t.b, t.c] {
            let v = verts[vi];
            entry.0.x = entry.0.x.min(v.x); entry.0.y = entry.0.y.min(v.y); entry.0.z = entry.0.z.min(v.z);
            entry.1.x = entry.1.x.max(v.x); entry.1.y = entry.1.y.max(v.y); entry.1.z = entry.1.z.max(v.z);
            g_min.x = g_min.x.min(v.x); g_min.y = g_min.y.min(v.y); g_min.z = g_min.z.min(v.z);
            g_max.x = g_max.x.max(v.x); g_max.y = g_max.y.max(v.y); g_max.z = g_max.z.max(v.z);
        }
    }
    let max_comp = comp_counts.values().copied().max().unwrap_or(0);
    let main_diag = comp_counts
        .iter()
        .max_by_key(|&(_, &c)| c)
        .and_then(|(r, _)| comp_bbox.get(r))
        .map(|(mn, mx)| mx.sub(*mn).len())
        .unwrap_or_else(|| g_max.sub(g_min).len())
        .max(1e-5);
    let small_tri_thresh = (max_comp / 200).max(16);

    let mut kept_tris = Vec::with_capacity(clean_tris.len());
    let mut kept_tri_uvs = if has_uvs { Vec::with_capacity(clean_tris.len()) } else { Vec::new() };
    let mut kept_tri_mats = if has_mats { Vec::with_capacity(clean_tris.len()) } else { Vec::new() };
    let mut pruned_shards = 0usize;
    for (ti, t) in clean_tris.into_iter().enumerate() {
        let r = find(&mut parent, t.a);
        let cnt = comp_counts[&r];
        let c_diag = comp_bbox.get(&r).map(|(mn, mx)| mx.sub(*mn).len()).unwrap_or(0.0);
        // Smart spatial-aware filter: prune only tiny floating debris (<32 tris OR tiny volume + <0.5% tris),
        // preserving legitimate detached sub-parts (eyes, buttons, visors, armor plates).
        let is_debris = cnt < 32 || (cnt < small_tri_thresh && c_diag < main_diag * 0.045);
        if !is_debris || cnt == max_comp {
            kept_tris.push(t);
            if has_uvs { kept_tri_uvs.push(clean_tri_uvs[ti]); }
            if has_mats { kept_tri_mats.push(clean_tri_mats[ti]); }
        } else {
            pruned_shards += 1;
        }
    }

    let compacted = compact_vertices(Mesh {
        verts,
        colors,
        pbr_mr,
        tris: kept_tris,
        uvs: if has_uvs { src.uvs.clone() } else { Vec::new() },
        tri_uvs: kept_tri_uvs,
        tri_mat_ids: kept_tri_mats,
    });
    let mut edge_cnt: HashMap<(usize, usize), u32> = HashMap::with_capacity(compacted.tris.len() * 2);
    for t in &compacted.tris {
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    let non_manifold_edges = edge_cnt.values().filter(|&&c| c > 2).count();
    (compacted, removed_degen, pruned_shards, non_manifold_edges)
}

pub fn compute_surface_rms_error_pct(high: &Mesh, low: &Mesh) -> f32 {
    if high.verts.is_empty() || low.verts.is_empty() { return 0.0; }
    let mut bmin = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut bmax = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for &v in &high.verts {
        bmin.x = bmin.x.min(v.x); bmin.y = bmin.y.min(v.y); bmin.z = bmin.z.min(v.z);
        bmax.x = bmax.x.max(v.x); bmax.y = bmax.y.max(v.y); bmax.z = bmax.z.max(v.z);
    }
    let diag = bmax.sub(bmin).len().max(1e-5);
    let cell = (diag / 24.0).max(1e-4);
    let inv = 1.0 / cell;

    let mut grid: HashMap<(i32, i32, i32), Vec<Vec3>> = HashMap::new();
    for &v in &high.verts {
        let k = (
            ((v.x - bmin.x) * inv).floor() as i32,
            ((v.y - bmin.y) * inv).floor() as i32,
            ((v.z - bmin.z) * inv).floor() as i32,
        );
        grid.entry(k).or_default().push(v);
    }

    let step = (low.verts.len() / 2000).max(1);
    let mut sum_sq = 0.0_f64;
    let mut cnt = 0usize;
    for &v in low.verts.iter().step_by(step) {
        let gk = (
            ((v.x - bmin.x) * inv).floor() as i32,
            ((v.y - bmin.y) * inv).floor() as i32,
            ((v.z - bmin.z) * inv).floor() as i32,
        );
        let mut best_d2 = f32::MAX;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gk.0 + dx, gk.1 + dy, gk.2 + dz)) {
                        for &hv in bucket {
                            let d2 = v.sub(hv).len_sq();
                            if d2 < best_d2 { best_d2 = d2; }
                        }
                    }
                }
            }
        }
        if best_d2 < f32::MAX {
            sum_sq += best_d2 as f64;
            cnt += 1;
        }
    }
    if cnt == 0 { return 0.0; }
    ((sum_sq / cnt as f64).sqrt() as f32 / diag) * 100.0
}
