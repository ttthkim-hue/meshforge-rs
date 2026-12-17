use std::collections::HashMap;
use std::thread;
use crate::glb_loader::SourcePbrSet;
use crate::mesh::{compute_smooth_vertex_normals, Mesh, Vec3};

pub struct BakedPbrMaps {
    pub albedo_png: Vec<u8>,
    pub normal_png: Vec<u8>,
    pub normal_dx_png: Option<Vec<u8>>,
    pub orm_png: Vec<u8>,
    pub ao_png: Vec<u8>,
    pub baked_texels: usize,
    pub ao_mean: f32,
    pub ao_std: f32,
    pub src_normal_samples: usize,
}

struct BitWriter {
    out: Vec<u8>,
    cur: u32,
    nbits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self { Self { out: Vec::with_capacity(cap), cur: 0, nbits: 0 } }
    #[inline]
    fn write_bits(&mut self, val: u32, len: u32) {
        self.cur |= val << self.nbits;
        self.nbits += len;
        while self.nbits >= 8 {
            self.out.push((self.cur & 0xFF) as u8);
            self.cur >>= 8;
            self.nbits -= 8;
        }
    }
    #[inline]
    fn write_rev_bits(&mut self, val: u32, len: u32) {
        let mut r = 0u32;
        for i in 0..len {
            if (val & (1 << (len - 1 - i))) != 0 { r |= 1 << i; }
        }
        self.write_bits(r, len);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 { self.out.push((self.cur & 0xFF) as u8); }
        self.out
    }
}

#[inline]
fn write_fixed_lit(bw: &mut BitWriter, sym: u32) {
    if sym <= 143 { bw.write_rev_bits(0b0011_0000 + sym, 8); }
    else if sym <= 255 { bw.write_rev_bits(0b1_1001_0000 + (sym - 144), 9); }
    else if sym <= 279 { bw.write_rev_bits(sym - 256, 7); }
    else { bw.write_rev_bits(0b1100_0000 + (sym - 280), 8); }
}

fn write_fixed_match(bw: &mut BitWriter, length: usize, dist: usize) {
    const LEN_BASE: [usize; 29] = [
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0,
    ];
    const DIST_BASE: [usize; 30] = [
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13,
    ];

    let mut li = 28usize;
    for k in 0..28 {
        if length < LEN_BASE[k + 1] { li = k; break; }
    }
    write_fixed_lit(bw, 257 + li as u32);
    if LEN_EXTRA[li] > 0 {
        bw.write_bits((length - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
    }

    let mut di = 29usize;
    for k in 0..29 {
        if dist < DIST_BASE[k + 1] { di = k; break; }
    }
    bw.write_rev_bits(di as u32, 5);
    if DIST_EXTRA[di] > 0 {
        bw.write_bits((dist - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
    }
}

fn zlib_compress_fast(raw: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(raw.len() / 4 + 64);
    bw.out.push(0x78);
    bw.out.push(0x01);
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);

    const HSIZE: usize = 32768;
    let mut head = vec![u32::MAX; HSIZE];
    let n = raw.len();
    let mut i = 0usize;

    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if i + 3 <= n {
            if i >= 3 && raw[i] == raw[i - 3] && raw[i + 1] == raw[i - 2] && raw[i + 2] == raw[i - 1] {
                let mut l = 3usize;
                let max_l = (n - i).min(258);
                while l < max_l && raw[i + l] == raw[i + l - 3] { l += 1; }
                best_len = l;
                best_dist = 3;
            } else if i >= 1 && raw[i] == raw[i - 1] && raw[i + 1] == raw[i - 1] && raw[i + 2] == raw[i - 1] {
                let mut l = 3usize;
                let max_l = (n - i).min(258);
                while l < max_l && raw[i + l] == raw[i - 1] { l += 1; }
                best_len = l;
                best_dist = 1;
            }

            let h = (((raw[i] as usize) << 10) ^ ((raw[i + 1] as usize) << 5) ^ (raw[i + 2] as usize)) & (HSIZE - 1);
            let prev = head[h];
            head[h] = i as u32;
            if best_len < 32 && prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist > 0 && dist <= 32768 && raw[p] == raw[i] && raw[p + 1] == raw[i + 1] && raw[p + 2] == raw[i + 2] {
                    let mut l = 3usize;
                    let max_l = (n - i).min(258);
                    while l < max_l && raw[p + l] == raw[i + l] { l += 1; }
                    if l > best_len {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }

        if best_len >= 3 {
            write_fixed_match(&mut bw, best_len, best_dist);
            i += best_len;
        } else {
            write_fixed_lit(&mut bw, raw[i] as u32);
            i += 1;
        }
    }
    write_fixed_lit(&mut bw, 256);
    let mut z = bw.finish();

    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in raw {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    z
}

pub fn encode_png_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }
    fn write_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let c = crc32(&out[start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }

    let row_bytes = width * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height);
    for y in 0..height {
        raw.push(1u8);
        let row = &rgb[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..row_bytes {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
        }
    }

    let z = zlib_compress_fast(&raw);

    let mut png = Vec::with_capacity(z.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_chunk(&mut png, b"IHDR", &ihdr);
    write_chunk(&mut png, b"IDAT", &z);
    write_chunk(&mut png, b"IEND", &[]);
    png
}

pub fn compute_tri_tbn(va: Vec3, vb: Vec3, vc: Vec3, ua: [f32; 2], ub: [f32; 2], uc: [f32; 2]) -> (Vec3, Vec3, Vec3, f32) {
    let e1 = vb.sub(va);
    let e2 = vc.sub(va);
    let n = e1.cross(e2).normalize();
    let du1 = ub[0] - ua[0];
    let dv1 = ub[1] - ua[1];
    let du2 = uc[0] - ua[0];
    let dv2 = uc[1] - ua[1];
    let det = du1 * dv2 - du2 * dv1;
    let raw_t = if det.abs() > 1e-10 {
        let inv = 1.0 / det;
        e1.scale(dv2 * inv).sub(e2.scale(dv1 * inv))
    } else {
        if n.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0).cross(n) } else { Vec3::new(0.0, 1.0, 0.0).cross(n) }
    };
    let t = raw_t.sub(n.scale(n.dot(raw_t))).normalize();
    let raw_b = if det.abs() > 1e-10 {
        let inv = 1.0 / det;
        e2.scale(du1 * inv).sub(e1.scale(du2 * inv))
    } else {
        n.cross(t)
    };
    let handedness = if n.cross(t).dot(raw_b) < 0.0 { -1.0 } else { 1.0 };
    let b = n.cross(t).scale(handedness).normalize();
    (t, b, n, handedness)
}

#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }
    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a.add(ab.scale(v)), 1.0 - v, v, 0.0);
    }
    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a.add(ac.scale(w)), 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b.add(c.sub(b).scale(w)), 0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a.add(ab.scale(v)).add(ac.scale(w)), u, v, w)
}

// v1.1.0: L2-cache 96^3 3D Voxel Occupancy Grid for real hemisphere ray-marched Ambient Occlusion
const VOX_RES: usize = 96;

struct VoxelOccupancy {
    bits: Vec<u64>,
    origin: Vec3,
    inv_vox: f32,
    vox_size: f32,
}

impl VoxelOccupancy {
    fn from_mesh(mesh: &Mesh, bmin: Vec3, bmax: Vec3) -> Self {
        let ext = bmax.sub(bmin);
        let max_ext = ext.x.max(ext.y).max(ext.z).max(1e-4);
        let pad = max_ext * 0.04;
        let origin = Vec3::new(bmin.x - pad, bmin.y - pad, bmin.z - pad);
        let span = max_ext + 2.0 * pad;
        let vox_size = span / (VOX_RES as f32);
        let inv_vox = 1.0 / vox_size;
        let n_words = (VOX_RES * VOX_RES * VOX_RES + 63) / 64;
        let mut grid = Self { bits: vec![0u64; n_words], origin, inv_vox, vox_size };

        for t in &mesh.tris {
            let (va, vb, vc) = (mesh.verts[t.a], mesh.verts[t.b], mesh.verts[t.c]);
            grid.mark_point(va);
            grid.mark_point(vb);
            grid.mark_point(vc);
            let e_max = vb.sub(va).len().max(vc.sub(va).len()).max(vc.sub(vb).len());
            let steps = ((e_max * inv_vox * 1.25).ceil() as usize).clamp(1, VOX_RES);
            if steps <= 1 {
                grid.mark_point(va.add(vb).add(vc).scale(1.0 / 3.0));
            } else {
                let inv_s = 1.0 / (steps as f32);
                for iu in 0..=steps {
                    let u = iu as f32 * inv_s;
                    for iv in 0..=(steps - iu) {
                        let v = iv as f32 * inv_s;
                        let w = 1.0 - u - v;
                        grid.mark_point(va.scale(w).add(vb.scale(u)).add(vc.scale(v)));
                    }
                }
            }
        }
        grid
    }

    #[inline]
    fn mark_point(&mut self, p: Vec3) {
        let gx = ((p.x - self.origin.x) * self.inv_vox) as isize;
        let gy = ((p.y - self.origin.y) * self.inv_vox) as isize;
        let gz = ((p.z - self.origin.z) * self.inv_vox) as isize;
        if gx >= 0 && gy >= 0 && gz >= 0
            && (gx as usize) < VOX_RES && (gy as usize) < VOX_RES && (gz as usize) < VOX_RES
        {
            let idx = ((gz as usize) * VOX_RES + (gy as usize)) * VOX_RES + (gx as usize);
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn is_occupied(&self, p: Vec3) -> bool {
        let gx = ((p.x - self.origin.x) * self.inv_vox) as isize;
        let gy = ((p.y - self.origin.y) * self.inv_vox) as isize;
        let gz = ((p.z - self.origin.z) * self.inv_vox) as isize;
        if gx < 0 || gy < 0 || gz < 0
            || (gx as usize) >= VOX_RES || (gy as usize) >= VOX_RES || (gz as usize) >= VOX_RES
        {
            return false;
        }
        let idx = ((gz as usize) * VOX_RES + (gy as usize)) * VOX_RES + (gx as usize);
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn trace_hemisphere_ao(&self, pos: Vec3, normal: Vec3, tangent: Vec3, bitangent: Vec3, dirs: &[[f32; 3]; 16]) -> f32 {
        // Dense 0.9-voxel stepping (no thin-wall tunneling!) up to ~25 voxels (~26% of model span)
        let start = pos.add(normal.scale(self.vox_size * 1.75));
        let step_len = self.vox_size * 0.90;
        let mut occ = 0.0f32;
        for d in dirs {
            let dir = tangent.scale(d[0]).add(bitangent.scale(d[1])).add(normal.scale(d[2]));
            let mut sp = start.add(dir.scale(step_len * 1.5));
            let delta = dir.scale(step_len);
            for step_i in 0..26u32 {
                if self.is_occupied(sp) {
                    occ += 1.0 / (1.0 + 0.045 * (step_i as f32));
                    break;
                }
                sp = sp.add(delta);
            }
        }
        (1.0 - (occ / 16.0) * 1.18).clamp(0.18, 1.0)
    }
}

fn build_hemi_dirs_16() -> [[f32; 3]; 16] {
    let mut dirs = [[0.0f32; 3]; 16];
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..16 {
        let u = (i as f32 + 0.5) / 16.0;
        // Cosine-weighted hemisphere with z >= 0.22 to prevent grazing self-hits
        let z = (0.22 + 0.78 * (1.0 - u)).sqrt().clamp(0.22, 0.995);
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * (i as f32);
        dirs[i] = [r * phi.cos(), r * phi.sin(), z];
    }
    dirs
}

// v1.1.0: Exact Closest-Point Barycentric Projection + Source Normal Map Re-Projection
// + Real 16-Ray 96^3 Voxel Cone-Marched Geometric AO + glTF-Spec OpenGL Normal + Optional DirectX Normal PNG!
pub fn bake_4map_pbr_parallel(
    high: &Mesh,
    low: &Mesh,
    src_pbr: Option<&SourcePbrSet>,
    tex_size: usize,
    n_threads: usize,
    flip_y_directx: bool,
) -> BakedPbrMaps {
    let tex_size = tex_size.max(4);
    if high.verts.is_empty() || high.tris.is_empty() || low.tris.is_empty() || low.uvs.is_empty() {
        let px = tex_size * tex_size;
        let alb = vec![128u8; px * 3];
        let mut nrm = vec![128u8; px * 3];
        let mut orm = vec![140u8; px * 3];
        let ao = vec![255u8; px * 3];
        for k in 0..px {
            nrm[k * 3 + 2] = 255;
            orm[k * 3] = 255;
            orm[k * 3 + 2] = 40;
        }
        let normal_png = encode_png_rgb(tex_size, tex_size, &nrm);
        let normal_dx_png = if flip_y_directx { Some(normal_png.clone()) } else { None };
        return BakedPbrMaps {
            albedo_png: encode_png_rgb(tex_size, tex_size, &alb),
            normal_png,
            normal_dx_png,
            orm_png: encode_png_rgb(tex_size, tex_size, &orm),
            ao_png: encode_png_rgb(tex_size, tex_size, &ao),
            baked_texels: 0,
            ao_mean: 1.0,
            ao_std: 0.0,
            src_normal_samples: 0,
        };
    }

    let mut bmin = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut bmax = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for &v in &high.verts {
        bmin.x = bmin.x.min(v.x); bmin.y = bmin.y.min(v.y); bmin.z = bmin.z.min(v.z);
        bmax.x = bmax.x.max(v.x); bmax.y = bmax.y.max(v.y); bmax.z = bmax.z.max(v.z);
    }
    let diag = bmax.sub(bmin).len().max(1e-5);
    let cell = (diag / 32.0).max(1e-4);
    let inv_c = 1.0 / cell;

    let voxel_occ = VoxelOccupancy::from_mesh(high, bmin, bmax);
    let hemi_dirs = build_hemi_dirs_16();

    let high_v_nrms = compute_smooth_vertex_normals(high);
    let low_v_nrms = compute_smooth_vertex_normals(low);
    let has_high_uv = !high.uvs.is_empty() && high.tri_uvs.len() == high.tris.len();

    let mut high_f_nrms = Vec::with_capacity(high.tris.len());
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(high.tris.len() / 4 + 64);
    let mut large_tris: Vec<usize> = Vec::new();
    for (hti, t) in high.tris.iter().enumerate() {
        let (va, vb, vc) = (high.verts[t.a], high.verts[t.b], high.verts[t.c]);
        high_f_nrms.push(vb.sub(va).cross(vc.sub(va)).normalize());
        let tx0 = ((va.x.min(vb.x).min(vc.x) - bmin.x) * inv_c).floor() as i32;
        let ty0 = ((va.y.min(vb.y).min(vc.y) - bmin.y) * inv_c).floor() as i32;
        let tz0 = ((va.z.min(vb.z).min(vc.z) - bmin.z) * inv_c).floor() as i32;
        let tx1 = ((va.x.max(vb.x).max(vc.x) - bmin.x) * inv_c).floor() as i32;
        let ty1 = ((va.y.max(vb.y).max(vc.y) - bmin.y) * inv_c).floor() as i32;
        let tz1 = ((va.z.max(vb.z).max(vc.z) - bmin.z) * inv_c).floor() as i32;
        let span_cells = (tx1 - tx0 + 1).max(1) as i64
            * (ty1 - ty0 + 1).max(1) as i64
            * (tz1 - tz0 + 1).max(1) as i64;
        if span_cells <= 64 {
            for gx in tx0..=tx1 {
                for gy in ty0..=ty1 {
                    for gz in tz0..=tz1 {
                        grid.entry((gx, gy, gz)).or_default().push(hti);
                    }
                }
            }
        } else {
            large_tris.push(hti);
        }
    }

    let mut row_tris: Vec<Vec<usize>> = vec![Vec::new(); tex_size];
    for (ti, _) in low.tris.iter().enumerate() {
        let ui = low.tri_uvs[ti];
        let (ua, ub, uc) = (low.uvs[ui[0]], low.uvs[ui[1]], low.uvs[ui[2]]);
        let min_y = ((ua[1].min(ub[1]).min(uc[1]) * tex_size as f32).floor() as isize).max(0) as usize;
        let max_y = ((ua[1].max(ub[1]).max(uc[1]) * tex_size as f32).ceil() as usize).min(tex_size - 1);
        for y in min_y..=max_y { row_tris[y].push(ti); }
    }

    let workers = n_threads.clamp(1, 32);
    let rows_per_worker = (tex_size + workers - 1) / workers;
    let total_px = tex_size * tex_size;
    let mut alb = vec![128u8; total_px * 3];
    let mut nrm = vec![128u8; total_px * 3];
    let mut orm = vec![128u8; total_px * 3];
    let mut ao = vec![255u8; total_px * 3];
    let mut mask = vec![false; total_px];
    let mut total_baked = 0usize;
    let mut total_src_nrm = 0usize;
    let mut ao_sum = 0.0f64;
    let mut ao_sq_sum = 0.0f64;

    let edge_fn = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| -> f32 {
        (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
    };

    let grid_ref = &grid;
    let large_tris_ref = &large_tris;
    let row_tris_ref = &row_tris;
    let high_n_ref = &high_v_nrms;
    let high_fn_ref = &high_f_nrms;
    let low_n_ref = &low_v_nrms;
    let voxel_ref = &voxel_occ;
    let dirs_ref = &hemi_dirs;
    let cell_thresh_sq = (cell * 0.35) * (cell * 0.35);
    let backface_penalty = cell * cell * 4.0;

    type WorkerChunk = (usize, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<bool>, usize, usize, f64, f64);
    let results: Vec<WorkerChunk> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let y0 = w * rows_per_worker;
            let y1 = (y0 + rows_per_worker).min(tex_size);
            if y0 >= y1 { continue; }
            handles.push(s.spawn(move || {
                let h = y1 - y0;
                let mut l_alb = vec![128u8; h * tex_size * 3];
                let mut l_nrm = vec![0u8; h * tex_size * 3];
                let mut l_orm = vec![0u8; h * tex_size * 3];
                let mut l_ao = vec![255u8; h * tex_size * 3];
                for k in 0..(h * tex_size) {
                    l_nrm[k * 3] = 128; l_nrm[k * 3 + 1] = 128; l_nrm[k * 3 + 2] = 255;
                    l_orm[k * 3] = 255; l_orm[k * 3 + 1] = 140; l_orm[k * 3 + 2] = 40;
                }
                let mut l_mask = vec![false; h * tex_size];
                let mut cnt = 0usize;
                let mut src_n_cnt = 0usize;
                let mut l_ao_sum = 0.0f64;
                let mut l_ao_sq = 0.0f64;

                for py in y0..y1 {
                    let ly = py - y0;
                    for &ti in &row_tris_ref[py] {
                        let t = low.tris[ti];
                        let ui = low.tri_uvs[ti];
                        let (ua, ub, uc) = (low.uvs[ui[0]], low.uvs[ui[1]], low.uvs[ui[2]]);
                        let denom = edge_fn(ua, ub, uc);
                        if denom.abs() < 1e-10 { continue; }
                        let (va, vb, vc) = (low.verts[t.a], low.verts[t.b], low.verts[t.c]);
                        let (lna, lnb, lnc) = (low_n_ref[t.a], low_n_ref[t.b], low_n_ref[t.c]);
                        let (tri_t, _tri_b, _fnrm, handedness) = compute_tri_tbn(va, vb, vc, ua, ub, uc);
                        let min_x = ((ua[0].min(ub[0]).min(uc[0]) * tex_size as f32).floor() as isize).max(0) as usize;
                        let max_x = ((ua[0].max(ub[0]).max(uc[0]) * tex_size as f32).ceil() as usize).min(tex_size - 1);

                        for px in min_x..=max_x {
                            let p = [(px as f32 + 0.5) / tex_size as f32, (py as f32 + 0.5) / tex_size as f32];
                            let w0 = edge_fn(ub, uc, p) / denom;
                            let w1 = edge_fn(uc, ua, p) / denom;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 { continue; }

                            let pos = va.scale(w0).add(vb.scale(w1)).add(vc.scale(w2));
                            let low_n = lna.scale(w0).add(lnb.scale(w1)).add(lnc.scale(w2)).normalize();
                            let t_vec = tri_t.sub(low_n.scale(low_n.dot(tri_t))).normalize();
                            let b_vec = low_n.cross(t_vec).scale(handedness).normalize();

                            let gk = (
                                ((pos.x - bmin.x) * inv_c).floor() as i32,
                                ((pos.y - bmin.y) * inv_c).floor() as i32,
                                ((pos.z - bmin.z) * inv_c).floor() as i32,
                            );

                            let mut best_score = f32::MAX;
                            let mut best_hti = usize::MAX;
                            let mut best_bary = (1.0f32, 0.0f32, 0.0f32);
                            let mut best_pos = pos;

                            let eval_bucket = |key: (i32, i32, i32),
                                               b_score: &mut f32,
                                               b_hti: &mut usize,
                                               b_bary: &mut (f32, f32, f32),
                                               b_pos: &mut Vec3| {
                                if let Some(bucket) = grid_ref.get(&key) {
                                    for &hti in bucket {
                                        let ht = high.tris[hti];
                                        let (cp, b0, b1, b2) = closest_point_on_triangle(
                                            pos, high.verts[ht.a], high.verts[ht.b], high.verts[ht.c],
                                        );
                                        let d2 = pos.sub(cp).len_sq();
                                        let ndot = high_fn_ref[hti].dot(low_n);
                                        let score = if ndot >= 0.05 { d2 } else { d2 * 16.0 + backface_penalty };
                                        if score < *b_score {
                                            *b_score = score;
                                            *b_hti = hti;
                                            *b_bary = (b0, b1, b2);
                                            *b_pos = cp;
                                        }
                                    }
                                }
                            };

                            eval_bucket(gk, &mut best_score, &mut best_hti, &mut best_bary, &mut best_pos);
                            if !large_tris_ref.is_empty() {
                                for &hti in large_tris_ref {
                                    let ht = high.tris[hti];
                                    let (cp, b0, b1, b2) = closest_point_on_triangle(
                                        pos, high.verts[ht.a], high.verts[ht.b], high.verts[ht.c],
                                    );
                                    let d2 = pos.sub(cp).len_sq();
                                    let ndot = high_fn_ref[hti].dot(low_n);
                                    let score = if ndot >= 0.05 { d2 } else { d2 * 16.0 + backface_penalty };
                                    if score < best_score {
                                        best_score = score;
                                        best_hti = hti;
                                        best_bary = (b0, b1, b2);
                                        best_pos = cp;
                                    }
                                }
                            }
                            if best_hti == usize::MAX || best_score > cell_thresh_sq {
                                for dx in -1i32..=1 {
                                    for dy in -1i32..=1 {
                                        for dz in -1i32..=1 {
                                            if dx == 0 && dy == 0 && dz == 0 { continue; }
                                            eval_bucket((gk.0 + dx, gk.1 + dy, gk.2 + dz), &mut best_score, &mut best_hti, &mut best_bary, &mut best_pos);
                                        }
                                    }
                                }
                            }
                            if best_hti == usize::MAX {
                                for dx in -2i32..=2 {
                                    for dy in -2i32..=2 {
                                        for dz in -2i32..=2 {
                                            if dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1 { continue; }
                                            eval_bucket((gk.0 + dx, gk.1 + dy, gk.2 + dz), &mut best_score, &mut best_hti, &mut best_bary, &mut best_pos);
                                        }
                                    }
                                }
                            }

                            let (best_col, best_nrm, best_mr, src_ao, hit_pos) = if best_hti != usize::MAX {
                                let ht = high.tris[best_hti];
                                let (b0, b1, b2) = best_bary;
                                let mut h_nrm = high_n_ref[ht.a].scale(b0)
                                    .add(high_n_ref[ht.b].scale(b1))
                                    .add(high_n_ref[ht.c].scale(b2))
                                    .normalize();

                                let src_uv = if has_high_uv {
                                    let hui = high.tri_uvs[best_hti];
                                    let (hua, hub, huc) = (high.uvs[hui[0]], high.uvs[hui[1]], high.uvs[hui[2]]);
                                    Some(([
                                        hua[0] * b0 + hub[0] * b1 + huc[0] * b2,
                                        hua[1] * b0 + hub[1] * b1 + huc[1] * b2,
                                    ], hua, hub, huc))
                                } else {
                                    None
                                };

                                let mat_id = high.tri_mat_ids.get(best_hti).copied().unwrap_or(0);
                                let mat_pbr = src_pbr.and_then(|p| p.material_for(mat_id));

                                // Composite source material tangent-space normal map onto high-poly normal!
                                if let Some((uv, hua, hub, huc)) = src_uv {
                                    let src_norm_opt = mat_pbr
                                        .and_then(|mp| mp.normal.as_ref().map(|t| (t, mp.normal_scale)))
                                        .or_else(|| src_pbr.and_then(|p| p.normal.as_ref().map(|t| (t, 1.0))));
                                    if let Some((nrm_tex, nscale)) = src_norm_opt {
                                        let (ht_t, _ht_b, _ht_fn, ht_hand) = compute_tri_tbn(
                                            high.verts[ht.a], high.verts[ht.b], high.verts[ht.c],
                                            hua, hub, huc,
                                        );
                                        let ht_ortho = ht_t.sub(h_nrm.scale(h_nrm.dot(ht_t))).normalize();
                                        let hb_ortho = h_nrm.cross(ht_ortho).scale(ht_hand).normalize();
                                        let ns = nrm_tex.sample_bilinear(uv[0], uv[1]);
                                        let ts = Vec3::new(
                                            (ns.x * 2.0 - 1.0) * nscale,
                                            (ns.y * 2.0 - 1.0) * nscale,
                                            (ns.z * 2.0 - 1.0).max(0.05),
                                        ).normalize();
                                        h_nrm = ht_ortho.scale(ts.x)
                                            .add(hb_ortho.scale(ts.y))
                                            .add(h_nrm.scale(ts.z))
                                            .normalize();
                                        src_n_cnt += 1;
                                    }
                                }

                                let col = if let (Some((uv, _, _, _)), Some(mp)) = (src_uv, mat_pbr) {
                                    let fac = mp.base_color_factor;
                                    if let Some(ref tex) = mp.base_color {
                                        let s = tex.sample_bilinear(uv[0], uv[1]);
                                        Vec3::new((s.x * fac.x).clamp(0.0, 1.0), (s.y * fac.y).clamp(0.0, 1.0), (s.z * fac.z).clamp(0.0, 1.0))
                                    } else {
                                        fac
                                    }
                                } else if let (Some((uv, _, _, _)), Some(pbr)) = (src_uv, src_pbr) {
                                    if let Some(ref tex) = pbr.base_color {
                                        tex.sample_bilinear(uv[0], uv[1])
                                    } else {
                                        high.colors[ht.a].scale(b0).add(high.colors[ht.b].scale(b1)).add(high.colors[ht.c].scale(b2))
                                    }
                                } else {
                                    high.colors[ht.a].scale(b0).add(high.colors[ht.b].scale(b1)).add(high.colors[ht.c].scale(b2))
                                };

                                let mr = if let (Some((uv, _, _, _)), Some(mp)) = (src_uv, mat_pbr) {
                                    if let Some(ref mr_tex) = mp.metallic_roughness {
                                        let s = mr_tex.sample_bilinear(uv[0], uv[1]);
                                        [(s.z * mp.metallic_factor).clamp(0.0, 1.0), (s.y * mp.roughness_factor).clamp(0.04, 1.0)]
                                    } else {
                                        [mp.metallic_factor, mp.roughness_factor]
                                    }
                                } else if let (Some((uv, _, _, _)), Some(pbr)) = (src_uv, src_pbr) {
                                    if let Some(ref mr_tex) = pbr.metallic_roughness {
                                        let s = mr_tex.sample_bilinear(uv[0], uv[1]);
                                        [s.z.clamp(0.0, 1.0), s.y.clamp(0.04, 1.0)]
                                    } else {
                                        let ma = high.pbr_mr.get(ht.a).copied().unwrap_or([0.2, 0.5]);
                                        let mb = high.pbr_mr.get(ht.b).copied().unwrap_or([0.2, 0.5]);
                                        let mc = high.pbr_mr.get(ht.c).copied().unwrap_or([0.2, 0.5]);
                                        [ma[0] * b0 + mb[0] * b1 + mc[0] * b2, ma[1] * b0 + mb[1] * b1 + mc[1] * b2]
                                    }
                                } else {
                                    let ma = high.pbr_mr.get(ht.a).copied().unwrap_or([0.2, 0.5]);
                                    let mb = high.pbr_mr.get(ht.b).copied().unwrap_or([0.2, 0.5]);
                                    let mc = high.pbr_mr.get(ht.c).copied().unwrap_or([0.2, 0.5]);
                                    [ma[0] * b0 + mb[0] * b1 + mc[0] * b2, ma[1] * b0 + mb[1] * b1 + mc[1] * b2]
                                };

                                let occ = if let (Some((uv, _, _, _)), Some(mp)) = (src_uv, mat_pbr) {
                                    if let Some(ref ao_tex) = mp.occlusion {
                                        ao_tex.sample_bilinear(uv[0], uv[1]).x
                                    } else { 1.0 }
                                } else if let (Some((uv, _, _, _)), Some(pbr)) = (src_uv, src_pbr) {
                                    if let Some(ref ao_tex) = pbr.occlusion {
                                        ao_tex.sample_bilinear(uv[0], uv[1]).x
                                    } else { 1.0 }
                                } else { 1.0 };

                                (col, h_nrm, mr, occ, best_pos)
                            } else {
                                (Vec3::new(0.65, 0.65, 0.68), low_n, [0.20, 0.50], 1.0, pos)
                            };

                            // Real 16-ray 3D voxel cone-marched geometric ambient occlusion
                            let occ_n = low_n.scale(0.55).add(best_nrm.scale(0.45)).normalize();
                            let occ_t = t_vec.sub(occ_n.scale(occ_n.dot(t_vec))).normalize();
                            let occ_b = occ_n.cross(occ_t).normalize();
                            let ray_ao = voxel_ref.trace_hemisphere_ao(hit_pos, occ_n, occ_t, occ_b, dirs_ref);
                            let micro_ao = 0.86 + 0.14 * best_nrm.dot(low_n).clamp(0.0, 1.0);
                            let ao_f = (ray_ao * micro_ao * src_ao).clamp(0.15, 1.0);
                            l_ao_sum += ao_f as f64;
                            l_ao_sq += (ao_f as f64) * (ao_f as f64);

                            let ao_u8 = (ao_f * 255.0) as u8;
                            let rgh_u8 = (best_mr[1] * 255.0).clamp(0.0, 255.0) as u8;
                            let met_u8 = (best_mr[0] * 255.0).clamp(0.0, 255.0) as u8;

                            let li = ly * tex_size + px;
                            l_alb[li * 3] = (best_col.x * 255.0).clamp(0.0, 255.0) as u8;
                            l_alb[li * 3 + 1] = (best_col.y * 255.0).clamp(0.0, 255.0) as u8;
                            l_alb[li * 3 + 2] = (best_col.z * 255.0).clamp(0.0, 255.0) as u8;

                            // Always store glTF-2.0 compliant OpenGL (+Y) tangent-space normal in primary map
                            let ts_x = best_nrm.dot(t_vec);
                            let ts_y = best_nrm.dot(b_vec);
                            let ts_z = best_nrm.dot(low_n).max(0.10);
                            let ts_n = Vec3::new(ts_x, ts_y, ts_z).normalize();
                            l_nrm[li * 3] = ((ts_n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                            l_nrm[li * 3 + 1] = ((ts_n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                            l_nrm[li * 3 + 2] = ((ts_n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;

                            l_orm[li * 3] = ao_u8;
                            l_orm[li * 3 + 1] = rgh_u8;
                            l_orm[li * 3 + 2] = met_u8;
                            l_ao[li * 3] = ao_u8;
                            l_ao[li * 3 + 1] = ao_u8;
                            l_ao[li * 3 + 2] = ao_u8;
                            l_mask[li] = true;
                            cnt += 1;
                        }
                    }
                }
                (y0, l_alb, l_nrm, l_orm, l_ao, l_mask, cnt, src_n_cnt, l_ao_sum, l_ao_sq)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (y0, l_alb, l_nrm, l_orm, l_ao, l_mask, cnt, src_n_cnt, l_ao_sum, l_ao_sq) in results {
        total_baked += cnt;
        total_src_nrm += src_n_cnt;
        ao_sum += l_ao_sum;
        ao_sq_sum += l_ao_sq;
        let pixels = l_mask.len();
        alb[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&l_alb);
        nrm[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&l_nrm);
        orm[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&l_orm);
        ao[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&l_ao);
        mask[y0 * tex_size..y0 * tex_size + pixels].copy_from_slice(&l_mask);
    }

    for _ in 0..8 {
        let (pa, pn, po, pao, pm) = (alb.clone(), nrm.clone(), orm.clone(), ao.clone(), mask.clone());
        let strips: Vec<(usize, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<bool>)> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(workers);
            for w in 0..workers {
                let y0 = (w * rows_per_worker).max(1);
                let y1 = ((w + 1) * rows_per_worker).min(tex_size - 1);
                if y0 >= y1 { continue; }
                let (pa_r, pn_r, po_r, pao_r, pm_r) = (&pa, &pn, &po, &pao, &pm);
                hs.push(s.spawn(move || {
                    let mut sa = pa_r[y0 * tex_size * 3..y1 * tex_size * 3].to_vec();
                    let mut sn = pn_r[y0 * tex_size * 3..y1 * tex_size * 3].to_vec();
                    let mut so = po_r[y0 * tex_size * 3..y1 * tex_size * 3].to_vec();
                    let mut sao = pao_r[y0 * tex_size * 3..y1 * tex_size * 3].to_vec();
                    let mut sm = pm_r[y0 * tex_size..y1 * tex_size].to_vec();
                    for py in y0..y1 {
                        let ly = py - y0;
                        for x in 1..(tex_size - 1) {
                            let i = py * tex_size + x;
                            if pm_r[i] { continue; }
                            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                                let ni = ((py as isize + dy) as usize) * tex_size + ((x as isize + dx) as usize);
                                if pm_r[ni] {
                                    let li = ly * tex_size + x;
                                    sa[li * 3..li * 3 + 3].copy_from_slice(&pa_r[ni * 3..ni * 3 + 3]);
                                    sn[li * 3..li * 3 + 3].copy_from_slice(&pn_r[ni * 3..ni * 3 + 3]);
                                    so[li * 3..li * 3 + 3].copy_from_slice(&po_r[ni * 3..ni * 3 + 3]);
                                    sao[li * 3..li * 3 + 3].copy_from_slice(&pao_r[ni * 3..ni * 3 + 3]);
                                    sm[li] = true;
                                    break;
                                }
                            }
                        }
                    }
                    (y0, sa, sn, so, sao, sm)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (y0, sa, sn, so, sao, sm) in strips {
            let pixels = sm.len();
            alb[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&sa);
            nrm[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&sn);
            orm[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&so);
            ao[y0 * tex_size * 3..y0 * tex_size * 3 + pixels * 3].copy_from_slice(&sao);
            mask[y0 * tex_size..y0 * tex_size + pixels].copy_from_slice(&sm);
        }
    }

    let nrm_dx_opt = if flip_y_directx {
        let mut dx = nrm.clone();
        for k in 0..total_px {
            dx[k * 3 + 1] = 255u8.saturating_sub(dx[k * 3 + 1]);
        }
        Some(dx)
    } else {
        None
    };

    let (albedo_png, normal_png, orm_png, ao_png, normal_dx_png) = thread::scope(|s| {
        let h1 = s.spawn(|| encode_png_rgb(tex_size, tex_size, &alb));
        let h2 = s.spawn(|| encode_png_rgb(tex_size, tex_size, &nrm));
        let h3 = s.spawn(|| encode_png_rgb(tex_size, tex_size, &orm));
        let h4 = s.spawn(|| encode_png_rgb(tex_size, tex_size, &ao));
        let h5 = nrm_dx_opt.as_ref().map(|buf| s.spawn(move || encode_png_rgb(tex_size, tex_size, buf)));
        (
            h1.join().unwrap(),
            h2.join().unwrap(),
            h3.join().unwrap(),
            h4.join().unwrap(),
            h5.map(|h| h.join().unwrap()),
        )
    });

    let (ao_mean, ao_std) = if total_baked > 0 {
        let mean = ao_sum / (total_baked as f64);
        let var = (ao_sq_sum / (total_baked as f64) - mean * mean).max(0.0);
        (mean as f32, var.sqrt() as f32)
    } else {
        (1.0, 0.0)
    };

    BakedPbrMaps {
        albedo_png,
        normal_png,
        normal_dx_png,
        orm_png,
        ao_png,
        baked_texels: total_baked,
        ao_mean,
        ao_std,
        src_normal_samples: total_src_nrm,
    }
}
