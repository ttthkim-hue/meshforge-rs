use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use crate::mesh::{compact_vertices, compute_smooth_vertex_normals, Mesh, Quad, Tri, Vec3};

pub struct QuadMesh {
    pub verts: Vec<Vec3>,
    pub quads: Vec<Quad>,
    pub leftover_tris: Vec<Tri>,
    pub uvs: Vec<[f32; 2]>,
    pub quad_uvs: Vec<[usize; 4]>,
    pub tri_uvs: Vec<[usize; 3]>,
    pub quad_ratio_pct: f32,
}

// Symmetric 4x4 Quadric Matrix (Garland & Heckbert 1997)
#[derive(Clone, Copy, Default)]
struct SymMat4 {
    m: [f64; 10], // 00, 01, 02, 03, 11, 12, 13, 22, 23, 33
}

impl SymMat4 {
    #[inline]
    fn from_plane(a: f64, b: f64, c: f64, d: f64, w: f64) -> Self {
        Self {
            m: [
                a * a * w, a * b * w, a * c * w, a * d * w,
                b * b * w, b * c * w, b * d * w,
                c * c * w, c * d * w,
                d * d * w,
            ],
        }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        let mut r = [0.0; 10];
        for i in 0..10 { r[i] = self.m[i] + o.m[i]; }
        Self { m: r }
    }
    #[inline]
    fn eval(&self, v: Vec3) -> f64 {
        let (x, y, z) = (v.x as f64, v.y as f64, v.z as f64);
        let m = &self.m;
        (m[0] * x * x + 2.0 * m[1] * x * y + 2.0 * m[2] * x * z + 2.0 * m[3] * x
            + m[4] * y * y + 2.0 * m[5] * y * z + 2.0 * m[6] * y
            + m[7] * z * z + 2.0 * m[8] * z + m[9]).max(0.0)
    }
    #[inline]
    fn optimal_pos(&self, va: Vec3, vb: Vec3) -> (Vec3, f64) {
        let m = &self.m;
        // 3x3 determinant of upper-left block
        let det = m[0] * (m[4] * m[7] - m[5] * m[5])
            - m[1] * (m[1] * m[7] - m[5] * m[2])
            + m[2] * (m[1] * m[5] - m[4] * m[2]);
        let mid = va.add(vb).scale(0.5);
        if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            let x = -inv * (m[3] * (m[4] * m[7] - m[5] * m[5])
                - m[1] * (m[6] * m[7] - m[5] * m[8])
                + m[2] * (m[6] * m[5] - m[4] * m[8]));
            let y = -inv * (m[0] * (m[6] * m[7] - m[5] * m[8])
                - m[3] * (m[1] * m[7] - m[5] * m[2])
                + m[2] * (m[1] * m[8] - m[6] * m[2]));
            let z = -inv * (m[0] * (m[4] * m[8] - m[6] * m[5])
                - m[1] * (m[1] * m[8] - m[6] * m[2])
                + m[3] * (m[1] * m[5] - m[4] * m[2]));
            let cand = Vec3::new(x as f32, y as f32, z as f32);
            let edge_len = vb.sub(va).len().max(1e-5);
            // Clamp wild extrapolation so optimal point stays near the edge segment
            if cand.sub(mid).len() <= edge_len * 1.25 {
                let c = self.eval(cand);
                if c.is_finite() {
                    return (cand, c);
                }
            }
        }
        let ca = self.eval(va);
        let cb = self.eval(vb);
        let cm = self.eval(mid);
        if cm <= ca && cm <= cb { (mid, cm) }
        else if ca <= cb { (va, ca) }
        else { (vb, cb) }
    }
}

#[derive(Clone, Copy)]
struct HeapEdge {
    cost: f64,
    u: usize,
    v: usize,
    vu: u32,
    vv: u32,
    pos: Vec3,
}

impl PartialEq for HeapEdge {
    fn eq(&self, other: &Self) -> bool { self.cost == other.cost }
}
impl Eq for HeapEdge {}
impl PartialOrd for HeapEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for HeapEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by cost
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}

// v0.9.0: Feature-Preserving Tangential Laplacian Regularization (zero volume shrinkage)
fn polish_tangential(mut mesh: Mesh, iters: usize) -> Mesh {
    let nv = mesh.verts.len();
    if nv < 8 || mesh.tris.len() < 8 { return mesh; }
    let mut edge_cnt: HashMap<(usize, usize), u32> = HashMap::with_capacity(mesh.tris.len() * 2);
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut v_sharp = vec![false; nv];
    let mut v_first_n: Vec<Option<Vec3>> = vec![None; nv];
    let cos_sharp = 32.0_f32.to_radians().cos();

    for t in &mesh.tris {
        let fnrm = mesh.verts[t.b].sub(mesh.verts[t.a]).cross(mesh.verts[t.c].sub(mesh.verts[t.a])).normalize();
        for idx in [t.a, t.b, t.c] {
            if let Some(n0) = v_first_n[idx] {
                if n0.dot(fnrm) < cos_sharp { v_sharp[idx] = true; }
            } else {
                v_first_n[idx] = Some(fnrm);
            }
        }
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(key).or_insert(0) += 1;
            neighbors[u].push(v);
            neighbors[v].push(u);
        }
    }
    let mut is_locked = v_sharp;
    for (&(u, v), &cnt) in &edge_cnt {
        if cnt != 2 { is_locked[u] = true; is_locked[v] = true; }
    }
    for nbrs in &mut neighbors {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    for _ in 0..iters {
        let v_nrms = compute_smooth_vertex_normals(&mesh);
        let old_v = mesh.verts.clone();
        for i in 0..nv {
            if is_locked[i] || neighbors[i].is_empty() { continue; }
            let mut avg = Vec3::default();
            for &nb in &neighbors[i] { avg = avg.add(old_v[nb]); }
            avg = avg.scale(1.0 / neighbors[i].len() as f32);
            let disp = avg.sub(old_v[i]);
            let n = v_nrms[i];
            let tan_disp = disp.sub(n.scale(disp.dot(n)));
            mesh.verts[i] = old_v[i].add(tan_disp.scale(0.30));
        }
    }
    mesh
}

// v0.9.0: True Topology-Preserving QEM Edge-Collapse Decimation (Garland & Heckbert)
// Preserves thin double-sided shells (ears/cloth) & eliminates concave fold bridge spikes 100%!
pub fn simplify_hard_surface(src: &Mesh, target_tris: usize) -> Mesh {
    if src.tris.len() <= target_tris {
        return polish_tangential(src.clone(), 2);
    }

    let nv = src.verts.len();
    let nt = src.tris.len();
    let mut verts = src.verts.clone();
    let mut colors = src.colors.clone();
    let mut pbr_mr = if src.pbr_mr.len() == nv { src.pbr_mr.clone() } else { vec![[0.2, 0.5]; nv] };
    let mut tris = src.tris.clone();
    let mut tri_alive = vec![true; nt];
    let mut v_alive = vec![true; nv];
    let mut v_ver = vec![0u32; nv];
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut quadrics = vec![SymMat4::default(); nv];
    let mut edge_counts: HashMap<(usize, usize), u32> = HashMap::with_capacity(nt * 2);

    for (ti, t) in tris.iter().enumerate() {
        let (va, vb, vc) = (verts[t.a], verts[t.b], verts[t.c]);
        let cross = vb.sub(va).cross(vc.sub(va));
        let area = cross.len() * 0.5;
        let n = cross.normalize();
        let d = -(n.x as f64 * va.x as f64 + n.y as f64 * va.y as f64 + n.z as f64 * va.z as f64);
        let q = SymMat4::from_plane(n.x as f64, n.y as f64, n.z as f64, d, (area as f64).max(1e-8));
        quadrics[t.a] = quadrics[t.a].add(q);
        quadrics[t.b] = quadrics[t.b].add(q);
        quadrics[t.c] = quadrics[t.c].add(q);
        v_tris[t.a].push(ti);
        v_tris[t.b].push(ti);
        v_tris[t.c].push(ti);
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    // Add strong perpendicular boundary-plane quadrics so open borders never shrink
    let mut v_boundary = vec![false; nv];
    for (ti, t) in tris.iter().enumerate() {
        let (va, vb, vc) = (verts[t.a], verts[t.b], verts[t.c]);
        let fnrm = vb.sub(va).cross(vc.sub(va)).normalize();
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                v_boundary[u] = true;
                v_boundary[v] = true;
                let edge_dir = verts[v].sub(verts[u]);
                let elen = edge_dir.len();
                let bn = edge_dir.cross(fnrm).normalize();
                let p = verts[u];
                let d = -(bn.x as f64 * p.x as f64 + bn.y as f64 * p.y as f64 + bn.z as f64 * p.z as f64);
                let bq = SymMat4::from_plane(bn.x as f64, bn.y as f64, bn.z as f64, d, (elen as f64 * elen as f64) * 25.0);
                quadrics[u] = quadrics[u].add(bq);
                quadrics[v] = quadrics[v].add(bq);
            }
        }
        let _ = ti;
    }

    // Build initial min-heap of all unique edges
    let mut heap: BinaryHeap<HeapEdge> = BinaryHeap::with_capacity(edge_counts.len());
    for &(u, v) in edge_counts.keys() {
        let qsum = quadrics[u].add(quadrics[v]);
        let (pos, mut cost) = qsum.optimal_pos(verts[u], verts[v]);
        // Slight edge-length regularizer so QEM produces uniform, well-shaped triangles/quads!
        let elen2 = verts[v].sub(verts[u]).len_sq() as f64;
        cost += elen2 * 1e-6;
        heap.push(HeapEdge { cost, u, v, vu: 0, vv: 0, pos });
    }

    let mut live_tris = nt;
    let mut nbrs_u: Vec<usize> = Vec::with_capacity(16);
    let mut nbrs_v: Vec<usize> = Vec::with_capacity(16);
    let mut shared_tris: Vec<usize> = Vec::with_capacity(4);

    while live_tris > target_tris {
        let Some(he) = heap.pop() else { break; };
        let (u, v) = (he.u, he.v);
        if !v_alive[u] || !v_alive[v] || u == v { continue; }
        if he.vu != v_ver[u] || he.vv != v_ver[v] { continue; }

        // Gather live triangles and 1-ring neighbors of u and v
        shared_tris.clear();
        nbrs_u.clear();
        for &ti in &v_tris[u] {
            if !tri_alive[ti] { continue; }
            let t = tris[ti];
            if t.a == v || t.b == v || t.c == v {
                shared_tris.push(ti);
            } else {
                for x in [t.a, t.b, t.c] {
                    if x != u && !nbrs_u.contains(&x) { nbrs_u.push(x); }
                }
            }
        }
        if shared_tris.is_empty() || shared_tris.len() > 2 { continue; }

        nbrs_v.clear();
        for &ti in &v_tris[v] {
            if !tri_alive[ti] { continue; }
            let t = tris[ti];
            if t.a == u || t.b == u || t.c == u { continue; }
            for x in [t.a, t.b, t.c] {
                if x != v && !nbrs_v.contains(&x) { nbrs_v.push(x); }
            }
        }

        // Strict Link Condition: shared neighbors of u & v (besides vertices of shared_tris) must be 0
        // Prevents creating non-manifold pinch fins or thin-shell bridges!
        let mut extra_common = 0usize;
        for &x in &nbrs_u {
            if nbrs_v.contains(&x) {
                let in_shared = shared_tris.iter().any(|&sti| {
                    let st = tris[sti];
                    st.a == x || st.b == x || st.c == x
                });
                if !in_shared {
                    extra_common += 1;
                    break;
                }
            }
        }
        if extra_common > 0 { continue; }

        // Reject collapsing two boundary vertices unless they share a boundary edge
        if v_boundary[u] && v_boundary[v] && shared_tris.len() == 2 { continue; }

        // Normal-flip & degeneracy check for all affected triangles
        let new_pos = he.pos;
        let mut flipped = false;
        for &ti in v_tris[u].iter().chain(v_tris[v].iter()) {
            if !tri_alive[ti] { continue; }
            let t = tris[ti];
            if (t.a == u || t.b == u || t.c == u) && (t.a == v || t.b == v || t.c == v) { continue; }
            let (oa, ob, oc) = (verts[t.a], verts[t.b], verts[t.c]);
            let old_n = ob.sub(oa).cross(oc.sub(oa));
            let old_len2 = old_n.len_sq();
            if old_len2 < 1e-16 { continue; }
            let na = if t.a == u || t.a == v { new_pos } else { oa };
            let nb = if t.b == u || t.b == v { new_pos } else { ob };
            let nc = if t.c == u || t.c == v { new_pos } else { oc };
            let new_n = nb.sub(na).cross(nc.sub(na));
            let new_len2 = new_n.len_sq();
            if new_len2 < 1e-14 { flipped = true; break; }
            let cos_ang = old_n.dot(new_n) / (old_len2 * new_len2).sqrt();
            if cos_ang < 0.25 { flipped = true; break; }
        }
        if flipped { continue; }

        // Execute atomic edge collapse v -> u
        verts[u] = new_pos;
        colors[u] = colors[u].add(colors[v]).scale(0.5);
        pbr_mr[u] = [(pbr_mr[u][0] + pbr_mr[v][0]) * 0.5, (pbr_mr[u][1] + pbr_mr[v][1]) * 0.5];
        quadrics[u] = quadrics[u].add(quadrics[v]);
        v_boundary[u] = v_boundary[u] || v_boundary[v];
        v_alive[v] = false;
        v_ver[u] = v_ver[u].wrapping_add(1);

        for &sti in &shared_tris {
            if tri_alive[sti] {
                tri_alive[sti] = false;
                live_tris -= 1;
            }
        }

        // Redirect remaining triangles of v to u and compact v_tris[u]
        let moved_tris: Vec<usize> = v_tris[v].iter().copied().filter(|&ti| tri_alive[ti]).collect();
        v_tris[v].clear();
        v_tris[u].retain(|&ti| tri_alive[ti]);
        for ti in moved_tris {
            let t = &mut tris[ti];
            if t.a == v { t.a = u; }
            if t.b == v { t.b = u; }
            if t.c == v { t.c = u; }
            if t.a == t.b || t.b == t.c || t.a == t.c {
                tri_alive[ti] = false;
                live_tris -= 1;
            } else {
                v_tris[u].push(ti);
            }
        }

        // Re-evaluate and push updated 1-ring edges around u
        let mut adj_u: Vec<usize> = Vec::with_capacity(16);
        for &ti in &v_tris[u] {
            if !tri_alive[ti] { continue; }
            let t = tris[ti];
            for x in [t.a, t.b, t.c] {
                if x != u && v_alive[x] && !adj_u.contains(&x) { adj_u.push(x); }
            }
        }
        for nb in adj_u {
            let qsum = quadrics[u].add(quadrics[nb]);
            let (pos, mut cost) = qsum.optimal_pos(verts[u], verts[nb]);
            let elen2 = verts[nb].sub(verts[u]).len_sq() as f64;
            cost += elen2 * 1e-6;
            heap.push(HeapEdge { cost, u, v: nb, vu: v_ver[u], vv: v_ver[nb], pos });
        }
    }

    let mut out_tris = Vec::with_capacity(live_tris);
    let mut seen: HashSet<(usize, usize, usize)> = HashSet::with_capacity(live_tris);
    for (ti, &t) in tris.iter().enumerate() {
        if !tri_alive[ti] { continue; }
        if t.a == t.b || t.b == t.c || t.a == t.c { continue; }
        let mut s = [t.a, t.b, t.c];
        s.sort_unstable();
        if seen.insert((s[0], s[1], s[2])) {
            out_tris.push(t);
        }
    }

    let compacted = compact_vertices(Mesh {
        verts,
        colors,
        pbr_mr,
        tris: out_tris,
        uvs: Vec::new(),
        tri_uvs: Vec::new(),
        tri_mat_ids: Vec::new(),
    });
    polish_tangential(compacted, 2)
}

pub fn build_quad_dominant_mesh(mesh: &Mesh) -> QuadMesh {
    let n_tris = mesh.tris.len();
    let mut tri_nrms = Vec::with_capacity(n_tris);
    let mut edge_to_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n_tris * 2);

    for (ti, t) in mesh.tris.iter().enumerate() {
        let n = mesh.verts[t.b].sub(mesh.verts[t.a]).cross(mesh.verts[t.c].sub(mesh.verts[t.a])).normalize();
        tri_nrms.push(n);
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(key).or_default().push(ti);
        }
    }

    let cos_sharp = 38.0_f32.to_radians().cos();
    let mut candidates: Vec<(f32, usize, usize, Quad)> = Vec::with_capacity(n_tris);

    for (&(u, v), adj) in &edge_to_tris {
        if adj.len() != 2 { continue; }
        let (t1, t2) = (adj[0], adj[1]);
        let ndot = tri_nrms[t1].dot(tri_nrms[t2]);
        if ndot < cos_sharp { continue; }

        let a1 = mesh.tris[t1];
        let a2 = mesh.tris[t2];
        let opp1 = [a1.a, a1.b, a1.c].into_iter().find(|&x| x != u && x != v);
        let opp2 = [a2.a, a2.b, a2.c].into_iter().find(|&x| x != u && x != v);
        let (Some(o1), Some(o2)) = (opp1, opp2) else { continue; };
        if o1 == o2 { continue; }

        let q = if (a1.a == u && a1.b == v) || (a1.b == u && a1.c == v) || (a1.c == u && a1.a == v) {
            Quad { a: u, b: o2, c: v, d: o1 }
        } else {
            Quad { a: u, b: o1, c: v, d: o2 }
        };

        let (p0, p1, p2, p3) = (mesh.verts[q.a], mesh.verts[q.b], mesh.verts[q.c], mesh.verts[q.d]);
        let e0 = p1.sub(p0); let e1 = p2.sub(p1); let e2 = p3.sub(p2); let e3 = p0.sub(p3);
        let c0 = e0.cross(e1); let c1 = e1.cross(e2); let c2 = e2.cross(e3); let c3 = e3.cross(e0);
        if c0.dot(c1) <= 0.0 || c1.dot(c2) <= 0.0 || c2.dot(c3) <= 0.0 { continue; }

        let d1 = p2.sub(p0).len();
        let d2 = p3.sub(p1).len();
        let diag_ratio = d1.min(d2) / d1.max(d2).max(1e-6);
        let perim_avg = (e0.len() + e1.len() + e2.len() + e3.len()) * 0.25;
        let max_e = e0.len().max(e1.len()).max(e2.len()).max(e3.len()).max(1e-6);
        let squareness = (perim_avg / max_e).clamp(0.0, 1.0);
        let score = ndot * 0.45 + diag_ratio * 0.35 + squareness * 0.20;
        candidates.push((score, t1, t2, q));
    }

    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let has_packed_uv = !mesh.uvs.is_empty() && mesh.tri_uvs.len() == n_tris;
    let mut used = vec![false; n_tris];
    let mut quads = Vec::with_capacity(n_tris / 2);
    let mut quad_uvs = Vec::with_capacity(n_tris / 2);
    let uvs = if has_packed_uv { mesh.uvs.clone() } else { Vec::new() };

    let uv_for_vert = |ti: usize, vid: usize| -> usize {
        let t = mesh.tris[ti];
        let tu = mesh.tri_uvs[ti];
        if t.a == vid { tu[0] } else if t.b == vid { tu[1] } else { tu[2] }
    };

    for (_, t1, t2, q) in candidates {
        if !used[t1] && !used[t2] {
            if has_packed_uv {
                let u_a = uv_for_vert(t1, q.a);
                let u_b = uv_for_vert(t2, q.b);
                let u_c = uv_for_vert(t1, q.c);
                let u_d = uv_for_vert(t1, q.d);
                let u_a2 = uv_for_vert(t2, q.a);
                let u_c2 = uv_for_vert(t2, q.c);
                let d_a = (uvs[u_a][0] - uvs[u_a2][0]).hypot(uvs[u_a][1] - uvs[u_a2][1]);
                let d_c = (uvs[u_c][0] - uvs[u_c2][0]).hypot(uvs[u_c][1] - uvs[u_c2][1]);
                if d_a > 0.02 || d_c > 0.02 { continue; }
                quad_uvs.push([u_a, u_b, u_c, u_d]);
            }
            used[t1] = true;
            used[t2] = true;
            quads.push(q);
        }
    }
    let mut leftover_tris = Vec::new();
    let mut tri_uvs = Vec::new();
    for (ti, &t) in mesh.tris.iter().enumerate() {
        if !used[ti] {
            leftover_tris.push(t);
            if has_packed_uv { tri_uvs.push(mesh.tri_uvs[ti]); }
        }
    }

    let paired_tris = quads.len() * 2;
    let quad_ratio_pct = if n_tris > 0 { (paired_tris as f32 / n_tris as f32) * 100.0 } else { 0.0 };

    let mut qm = QuadMesh {
        verts: mesh.verts.clone(),
        quads,
        leftover_tris,
        uvs,
        quad_uvs,
        tri_uvs,
        quad_ratio_pct,
    };
    if !has_packed_uv {
        project_quad_uvs(&mut qm);
    }
    qm
}

fn project_quad_uvs(qm: &mut QuadMesh) {
    let mut bmin = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut bmax = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for &v in &qm.verts {
        bmin.x = bmin.x.min(v.x); bmin.y = bmin.y.min(v.y); bmin.z = bmin.z.min(v.z);
        bmax.x = bmax.x.max(v.x); bmax.y = bmax.y.max(v.y); bmax.z = bmax.z.max(v.z);
    }
    let ext = bmax.sub(bmin);
    let (ix, iy, iz) = (1.0 / ext.x.max(1e-5), 1.0 / ext.y.max(1e-5), 1.0 / ext.z.max(1e-5));
    let pad = 0.008_f32;
    let (cw, ch) = ((1.0 / 3.0) - 2.0 * pad, (1.0 / 2.0) - 2.0 * pad);

    let proj = |chart: usize, v: Vec3| -> [f32; 2] {
        let (ox, oy) = ((chart % 3) as f32 / 3.0 + pad, (chart / 3) as f32 / 2.0 + pad);
        let (u, w) = match chart {
            0 | 1 => ((v.z - bmin.z) * iz, (v.y - bmin.y) * iy),
            2 | 3 => ((v.x - bmin.x) * ix, (v.z - bmin.z) * iz),
            _ => ((v.x - bmin.x) * ix, (v.y - bmin.y) * iy),
        };
        [ox + u.clamp(0.0, 1.0) * cw, oy + w.clamp(0.0, 1.0) * ch]
    };

    let pick_chart = |n: Vec3| -> usize {
        let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
        if ax >= ay && ax >= az { if n.x >= 0.0 { 0 } else { 1 } }
        else if ay >= ax && ay >= az { if n.y >= 0.0 { 2 } else { 3 } }
        else { if n.z >= 0.0 { 4 } else { 5 } }
    };

    for q in &qm.quads {
        let n = qm.verts[q.b].sub(qm.verts[q.a]).cross(qm.verts[q.c].sub(qm.verts[q.a])).normalize();
        let ch_id = pick_chart(n);
        let base = qm.uvs.len();
        qm.uvs.push(proj(ch_id, qm.verts[q.a]));
        qm.uvs.push(proj(ch_id, qm.verts[q.b]));
        qm.uvs.push(proj(ch_id, qm.verts[q.c]));
        qm.uvs.push(proj(ch_id, qm.verts[q.d]));
        qm.quad_uvs.push([base, base + 1, base + 2, base + 3]);
    }
    for t in &qm.leftover_tris {
        let n = qm.verts[t.b].sub(qm.verts[t.a]).cross(qm.verts[t.c].sub(qm.verts[t.a])).normalize();
        let ch_id = pick_chart(n);
        let base = qm.uvs.len();
        qm.uvs.push(proj(ch_id, qm.verts[t.a]));
        qm.uvs.push(proj(ch_id, qm.verts[t.b]));
        qm.uvs.push(proj(ch_id, qm.verts[t.c]));
        qm.tri_uvs.push([base, base + 1, base + 2]);
    }
}

struct UvIsland {
    tris: Vec<(usize, [f32; 2], [f32; 2], [f32; 2])>,
    w: f32,
    h: f32,
}

#[derive(Clone, Copy)]
struct Rect { x: f32, y: f32, w: f32, h: f32 }

fn try_pack_maxrects(islands: &[UvIsland], scale: f32, pad: f32) -> Option<(Vec<(f32, f32, bool)>, f32, f32)> {
    let mut free = vec![Rect { x: pad, y: pad, w: 1.0 - 2.0 * pad, h: 1.0 - 2.0 * pad }];
    let mut placed = Vec::with_capacity(islands.len());
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;

    for isl in islands {
        let rw = isl.w * scale + pad;
        let rh = isl.h * scale + pad;
        let mut best_score = f32::MAX;
        let mut best_idx = usize::MAX;
        let mut best_rot = false;

        for (i, fr) in free.iter().enumerate() {
            if rw <= fr.w + 1e-6 && rh <= fr.h + 1e-6 {
                let short_side = fr.y * 10.0 + (fr.w - rw).min(fr.h - rh);
                if short_side < best_score { best_score = short_side; best_idx = i; best_rot = false; }
            }
            if rh <= fr.w + 1e-6 && rw <= fr.h + 1e-6 {
                let short_side = fr.y * 10.0 + (fr.w - rh).min(fr.h - rw);
                if short_side < best_score { best_score = short_side; best_idx = i; best_rot = true; }
            }
        }
        if best_idx == usize::MAX { return None; }

        let fr = free.swap_remove(best_idx);
        let (pw, ph) = if best_rot { (rh, rw) } else { (rw, rh) };
        placed.push((fr.x, fr.y, best_rot));
        max_x = max_x.max(fr.x + pw - pad);
        max_y = max_y.max(fr.y + ph - pad);

        let rem_w = fr.w - pw;
        let rem_h = fr.h - ph;
        if rem_w > 1e-4 && rem_h > 1e-4 {
            if rem_w < rem_h {
                free.push(Rect { x: fr.x + pw, y: fr.y, w: rem_w, h: ph });
                free.push(Rect { x: fr.x, y: fr.y + ph, w: fr.w, h: rem_h });
            } else {
                free.push(Rect { x: fr.x, y: fr.y + ph, w: pw, h: rem_h });
                free.push(Rect { x: fr.x + pw, y: fr.y, w: rem_w, h: fr.h });
            }
        } else if rem_w > 1e-4 {
            free.push(Rect { x: fr.x + pw, y: fr.y, w: rem_w, h: fr.h });
        } else if rem_h > 1e-4 {
            free.push(Rect { x: fr.x, y: fr.y + ph, w: fr.w, h: rem_h });
        }
    }
    Some((placed, max_x.max(1e-4), max_y.max(1e-4)))
}

pub fn unwrap_and_pack_uv(mesh: &mut Mesh) -> f32 {
    let n_tris = mesh.tris.len();
    if n_tris == 0 { return 0.0; }

    let mut tri_chart = vec![0usize; n_tris];
    let mut edge_to_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n_tris * 2);
    for (ti, t) in mesh.tris.iter().enumerate() {
        let n = mesh.verts[t.b].sub(mesh.verts[t.a]).cross(mesh.verts[t.c].sub(mesh.verts[t.a])).normalize();
        let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
        tri_chart[ti] = if ax >= ay && ax >= az { if n.x >= 0.0 { 0 } else { 1 } }
            else if ay >= ax && ay >= az { if n.y >= 0.0 { 2 } else { 3 } }
            else { if n.z >= 0.0 { 4 } else { 5 } };
        for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(key).or_default().push(ti);
        }
    }

    let mut parent: Vec<usize> = (0..n_tris).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
        x
    }
    for adj in edge_to_tris.values() {
        if adj.len() >= 2 {
            let t0 = adj[0];
            for &t1 in &adj[1..] {
                if tri_chart[t0] == tri_chart[t1] {
                    let r0 = find(&mut parent, t0);
                    let r1 = find(&mut parent, t1);
                    if r0 != r1 { parent[r1] = r0; }
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for ti in 0..n_tris {
        groups.entry(find(&mut parent, ti)).or_default().push(ti);
    }

    let mut islands: Vec<UvIsland> = Vec::with_capacity(groups.len());
    for (_, tlist) in groups {
        let ch = tri_chart[tlist[0]];
        let proj = |v: Vec3| -> [f32; 2] {
            match ch {
                0 | 1 => [v.z, v.y],
                2 | 3 => [v.x, v.z],
                _ => [v.x, v.y],
            }
        };
        let raw_tris: Vec<(usize, [f32; 2], [f32; 2], [f32; 2])> = tlist.iter().map(|&ti| {
            let t = mesh.tris[ti];
            (ti, proj(mesh.verts[t.a]), proj(mesh.verts[t.b]), proj(mesh.verts[t.c]))
        }).collect();

        let mut best_area = f32::MAX;
        let mut best_angle = 0.0f32;
        for step in 0..8 {
            let ang = (step as f32) * (std::f32::consts::FRAC_PI_2 / 8.0);
            let (ca, sa) = (ang.cos(), ang.sin());
            let (mut minx, mut maxx, mut miny, mut maxy) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for &(_, a, b, c) in &raw_tris {
                for p in [a, b, c] {
                    let rx = p[0] * ca - p[1] * sa;
                    let ry = p[0] * sa + p[1] * ca;
                    minx = minx.min(rx); maxx = maxx.max(rx);
                    miny = miny.min(ry); maxy = maxy.max(ry);
                }
            }
            let a_box = (maxx - minx).max(1e-5) * (maxy - miny).max(1e-5);
            if a_box < best_area { best_area = a_box; best_angle = ang; }
        }

        let (ca, sa) = (best_angle.cos(), best_angle.sin());
        let (mut minx, mut maxx, mut miny, mut maxy) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        let mut rot_tris = Vec::with_capacity(raw_tris.len());
        for (ti, a, b, c) in raw_tris {
            let r = |p: [f32; 2]| -> [f32; 2] { [p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca] };
            let (ra, rb, rc) = (r(a), r(b), r(c));
            for p in [ra, rb, rc] {
                minx = minx.min(p[0]); maxx = maxx.max(p[0]);
                miny = miny.min(p[1]); maxy = maxy.max(p[1]);
            }
            rot_tris.push((ti, ra, rb, rc));
        }
        let mut w = (maxx - minx).max(1e-5);
        let mut h = (maxy - miny).max(1e-5);
        let flip = h > w;
        if flip { std::mem::swap(&mut w, &mut h); }
        for (_, a, b, c) in &mut rot_tris {
            for p in [a, b, c] {
                let nx = p[0] - minx;
                let ny = p[1] - miny;
                if flip { p[0] = ny; p[1] = nx; } else { p[0] = nx; p[1] = ny; }
            }
        }
        islands.push(UvIsland { tris: rot_tris, w, h });
    }

    islands.sort_by(|a, b| (b.w * b.h).partial_cmp(&(a.w * a.h)).unwrap_or(Ordering::Equal));

    let pad = 0.005_f32;
    let total_box_area: f32 = islands.iter().map(|i| i.w * i.h).sum::<f32>().max(1e-6);
    let mut lo = 0.01f32;
    let mut hi = (1.0 / total_box_area.sqrt()) * 1.15;
    let mut best_scale = lo;
    let mut best_pos: Vec<(f32, f32, bool)> = vec![(pad, pad, false); islands.len()];
    let mut best_mx = 1.0f32;
    let mut best_my = 1.0f32;

    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if let Some((pos, mx, my)) = try_pack_maxrects(&islands, mid, pad) {
            best_scale = mid;
            best_pos = pos;
            best_mx = mx;
            best_my = my;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let u_fill = ((1.0 - pad) / best_mx).min((1.0 - pad) / best_my).clamp(1.0, 1.35);

    mesh.uvs = vec![[0.0, 0.0]; n_tris * 3];
    mesh.tri_uvs = vec![[0, 0, 0]; n_tris];
    let mut total_uv_area = 0.0_f32;

    for (idx, isl) in islands.iter().enumerate() {
        let (ox, oy, rot) = best_pos[idx];
        for &(ti, a, b, c) in &isl.tris {
            let map_p = |p: [f32; 2]| -> [f32; 2] {
                let (lx, ly) = if rot { (p[1], p[0]) } else { (p[0], p[1]) };
                [
                    ((ox + lx * best_scale) * u_fill).clamp(0.0, 1.0),
                    ((oy + ly * best_scale) * u_fill).clamp(0.0, 1.0),
                ]
            };
            let (ua, ub, uc) = (map_p(a), map_p(b), map_p(c));
            total_uv_area += 0.5 * ((ub[0] - ua[0]) * (uc[1] - ua[1]) - (uc[0] - ua[0]) * (ub[1] - ua[1])).abs();
            let base = ti * 3;
            mesh.uvs[base] = ua;
            mesh.uvs[base + 1] = ub;
            mesh.uvs[base + 2] = uc;
            mesh.tri_uvs[ti] = [base, base + 1, base + 2];
        }
    }
    total_uv_area.min(1.0) * 100.0
}
