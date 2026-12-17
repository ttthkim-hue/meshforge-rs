use std::fs;
use std::io::Cursor;
use std::path::Path;
use serde_json::Value;
use crate::mesh::{Mesh, Tri, Vec3};

#[derive(Clone)]
pub struct SourceTexture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl SourceTexture {
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> Vec3 {
        if self.width == 0 || self.height == 0 || self.rgb.is_empty() {
            return Vec3::new(0.75, 0.75, 0.78);
        }
        let uu = u.rem_euclid(1.0);
        let vv = v.rem_euclid(1.0);
        let fx = uu * (self.width - 1) as f32;
        let fy = vv * (self.height - 1) as f32;
        let x0 = (fx.floor() as usize).min(self.width - 1);
        let y0 = (fy.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let get = |x: usize, y: usize| -> Vec3 {
            let idx = (y * self.width + x) * 3;
            Vec3::new(
                self.rgb[idx] as f32 / 255.0,
                self.rgb[idx + 1] as f32 / 255.0,
                self.rgb[idx + 2] as f32 / 255.0,
            )
        };
        let c00 = get(x0, y0);
        let c10 = get(x1, y0);
        let c01 = get(x0, y1);
        let c11 = get(x1, y1);
        let top = c00.scale(1.0 - tx).add(c10.scale(tx));
        let bot = c01.scale(1.0 - tx).add(c11.scale(tx));
        top.scale(1.0 - ty).add(bot.scale(ty))
    }
}

#[derive(Clone)]
pub struct SourceMaterialPbr {
    pub base_color: Option<SourceTexture>,
    pub base_color_factor: Vec3,
    pub metallic_roughness: Option<SourceTexture>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal: Option<SourceTexture>,
    pub normal_scale: f32,
    pub occlusion: Option<SourceTexture>,
}

impl SourceMaterialPbr {
    pub fn count_maps(&self) -> usize {
        self.base_color.is_some() as usize
            + self.metallic_roughness.is_some() as usize
            + self.normal.is_some() as usize
            + self.occlusion.is_some() as usize
    }
}

pub struct SourcePbrSet {
    pub base_color: Option<SourceTexture>,
    pub metallic_roughness: Option<SourceTexture>,
    pub normal: Option<SourceTexture>,
    pub occlusion: Option<SourceTexture>,
    pub materials: Vec<SourceMaterialPbr>,
}

impl SourcePbrSet {
    pub fn count_loaded(&self) -> usize {
        if !self.materials.is_empty() {
            return self.materials.iter().map(|m| m.count_maps()).sum();
        }
        self.base_color.is_some() as usize
            + self.metallic_roughness.is_some() as usize
            + self.normal.is_some() as usize
            + self.occlusion.is_some() as usize
    }

    #[inline]
    pub fn material_for(&self, mat_id: usize) -> Option<&SourceMaterialPbr> {
        if self.materials.is_empty() {
            None
        } else {
            self.materials.get(mat_id).or_else(|| self.materials.first())
        }
    }
}

fn decode_image_bytes(bytes: &[u8], mime: &str) -> Option<SourceTexture> {
    if mime.contains("png") || (bytes.len() > 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n") {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().ok()?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).ok()?;
        let data = &buf[..info.buffer_size()];
        let (w, h) = (info.width as usize, info.height as usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        match info.color_type {
            png::ColorType::Rgb => rgb.extend_from_slice(data),
            png::ColorType::Rgba => {
                for px in data.chunks_exact(4) { rgb.extend_from_slice(&px[0..3]); }
            }
            png::ColorType::Grayscale => {
                for &g in data { rgb.extend_from_slice(&[g, g, g]); }
            }
            png::ColorType::GrayscaleAlpha => {
                for px in data.chunks_exact(2) { rgb.extend_from_slice(&[px[0], px[0], px[0]]); }
            }
            _ => return None,
        }
        return Some(SourceTexture { width: w, height: h, rgb });
    }
    if mime.contains("jpeg") || mime.contains("jpg") || (bytes.len() > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8) {
        let mut dec = jpeg_decoder::Decoder::new(Cursor::new(bytes));
        let pixels = dec.decode().ok()?;
        let info = dec.info()?;
        let (w, h) = (info.width as usize, info.height as usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => rgb.extend_from_slice(&pixels),
            jpeg_decoder::PixelFormat::L8 => {
                for &g in &pixels { rgb.extend_from_slice(&[g, g, g]); }
            }
            _ => return None,
        }
        return Some(SourceTexture { width: w, height: h, rgb });
    }
    None
}

fn decode_texture_by_index(json: &Value, bin: &[u8], tex_idx: usize) -> Option<SourceTexture> {
    let tex = json.get("textures")?.get(tex_idx)?;
    let src_idx = tex.get("source")?.as_u64()? as usize;
    let img = json.get("images")?.get(src_idx)?;
    let bv_idx = img.get("bufferView")?.as_u64()? as usize;
    let mime = img.get("mimeType").and_then(|v| v.as_str()).unwrap_or("");
    let bv = json.get("bufferViews")?.get(bv_idx)?;
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let len = bv.get("byteLength")?.as_u64()? as usize;
    let end = off.checked_add(len)?;
    if end > bin.len() { return None; }
    decode_image_bytes(&bin[off..end], mime)
}

fn decode_material(json: &Value, bin: &[u8], mat: &Value) -> SourceMaterialPbr {
    let mut base_color = None;
    let mut base_color_factor = Vec3::new(1.0, 1.0, 1.0);
    let mut metallic_roughness = None;
    let mut metallic_factor = 0.20f32;
    let mut roughness_factor = 0.48f32;
    if let Some(pbr) = mat.get("pbrMetallicRoughness") {
        if let Some(arr) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
            if arr.len() >= 3 {
                base_color_factor = Vec3::new(
                    arr[0].as_f64().unwrap_or(1.0) as f32,
                    arr[1].as_f64().unwrap_or(1.0) as f32,
                    arr[2].as_f64().unwrap_or(1.0) as f32,
                );
            }
        }
        if let Some(mf) = pbr.get("metallicFactor").and_then(|v| v.as_f64()) {
            metallic_factor = (mf as f32).clamp(0.0, 1.0);
        }
        if let Some(rf) = pbr.get("roughnessFactor").and_then(|v| v.as_f64()) {
            roughness_factor = (rf as f32).clamp(0.04, 1.0);
        }
        if let Some(idx) = pbr.get("baseColorTexture").and_then(|t| t.get("index")).and_then(|v| v.as_u64()) {
            base_color = decode_texture_by_index(json, bin, idx as usize);
        }
        if let Some(idx) = pbr.get("metallicRoughnessTexture").and_then(|t| t.get("index")).and_then(|v| v.as_u64()) {
            metallic_roughness = decode_texture_by_index(json, bin, idx as usize);
        }
    }
    let normal_obj = mat.get("normalTexture");
    let normal = normal_obj
        .and_then(|t| t.get("index"))
        .and_then(|v| v.as_u64())
        .and_then(|idx| decode_texture_by_index(json, bin, idx as usize));
    let normal_scale = normal_obj
        .and_then(|t| t.get("scale"))
        .and_then(|v| v.as_f64())
        .map(|s| (s as f32).clamp(0.0, 4.0))
        .unwrap_or(1.0);
    let occlusion = mat.get("occlusionTexture")
        .and_then(|t| t.get("index"))
        .and_then(|v| v.as_u64())
        .and_then(|idx| decode_texture_by_index(json, bin, idx as usize));

    SourceMaterialPbr {
        base_color,
        base_color_factor,
        metallic_roughness,
        metallic_factor,
        roughness_factor,
        normal,
        normal_scale,
        occlusion,
    }
}

fn get_accessor_slice<'a>(json: &Value, bin: &'a [u8], acc_idx: usize) -> Option<(&'a [u8], usize, u64, usize)> {
    let acc = json.get("accessors")?.get(acc_idx)?;
    let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
    let count = acc.get("count")?.as_u64()? as usize;
    let comp_type = acc.get("componentType")?.as_u64()?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let bv = json.get("bufferViews")?.get(bv_idx)?;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let bv_len = bv.get("byteLength")?.as_u64()? as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let start = bv_off.checked_add(acc_off)?;
    let end = bv_off.checked_add(bv_len)?.min(bin.len());
    if start >= end { return None; }
    Some((&bin[start..end], count, comp_type, stride))
}

#[derive(Clone, Copy)]
struct Mat4 {
    // Column-major 4x4 matrix matching glTF 2.0 specification
    c: [[f32; 4]; 4],
}

impl Mat4 {
    fn identity() -> Self {
        Self {
            c: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = self.c[0][row] * rhs.c[col][0]
                    + self.c[1][row] * rhs.c[col][1]
                    + self.c[2][row] * rhs.c[col][2]
                    + self.c[3][row] * rhs.c[col][3];
            }
        }
        Self { c: out }
    }

    fn from_node(node: &Value) -> Self {
        if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
            if arr.len() == 16 {
                let mut c = [[0.0f32; 4]; 4];
                for col in 0..4 {
                    for row in 0..4 {
                        c[col][row] = arr[col * 4 + row].as_f64().unwrap_or(0.0) as f32;
                    }
                }
                return Self { c };
            }
        }
        let t = node.get("translation").and_then(|v| v.as_array()).map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            ]
        }).unwrap_or([0.0, 0.0, 0.0]);
        let s = node.get("scale").and_then(|v| v.as_array()).map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            ]
        }).unwrap_or([1.0, 1.0, 1.0]);
        let q = node.get("rotation").and_then(|v| v.as_array()).map(|a| {
            let qx = a.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let qy = a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let qz = a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let qw = a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            let n = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
            if n > 1e-8 { [qx / n, qy / n, qz / n, qw / n] } else { [0.0, 0.0, 0.0, 1.0] }
        }).unwrap_or([0.0, 0.0, 0.0, 1.0]);

        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        let xx = x * x; let yy = y * y; let zz = z * z;
        let xy = x * y; let xz = x * z; let yz = y * z;
        let wx = w * x; let wy = w * y; let wz = w * z;

        let r00 = 1.0 - 2.0 * (yy + zz);
        let r01 = 2.0 * (xy - wz);
        let r02 = 2.0 * (xz + wy);
        let r10 = 2.0 * (xy + wz);
        let r11 = 1.0 - 2.0 * (xx + zz);
        let r12 = 2.0 * (yz - wx);
        let r20 = 2.0 * (xz - wy);
        let r21 = 2.0 * (yz + wx);
        let r22 = 1.0 - 2.0 * (xx + yy);

        Self {
            c: [
                [r00 * s[0], r10 * s[0], r20 * s[0], 0.0],
                [r01 * s[1], r11 * s[1], r21 * s[1], 0.0],
                [r02 * s[2], r12 * s[2], r22 * s[2], 0.0],
                [t[0],       t[1],       t[2],       1.0],
            ],
        }
    }

    #[inline]
    fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.c[0][0] * p.x + self.c[1][0] * p.y + self.c[2][0] * p.z + self.c[3][0],
            self.c[0][1] * p.x + self.c[1][1] * p.y + self.c[2][1] * p.z + self.c[3][1],
            self.c[0][2] * p.x + self.c[1][2] * p.y + self.c[2][2] * p.z + self.c[3][2],
        )
    }

    #[inline]
    fn det3(&self) -> f32 {
        let a = self.c[0][0]; let b = self.c[1][0]; let c = self.c[2][0];
        let d = self.c[0][1]; let e = self.c[1][1]; let f = self.c[2][1];
        let g = self.c[0][2]; let h = self.c[1][2]; let i = self.c[2][2];
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    }
}

fn collect_mesh_instances(json: &Value) -> Vec<(usize, Mat4)> {
    let mut instances = Vec::new();
    let Some(nodes) = json.get("nodes").and_then(|v| v.as_array()) else {
        return instances;
    };
    if nodes.is_empty() {
        return instances;
    }

    let mut roots: Vec<usize> = Vec::new();
    let scene_idx = json.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if let Some(scene_nodes) = json
        .get("scenes")
        .and_then(|v| v.as_array())
        .and_then(|s| s.get(scene_idx).or_else(|| s.first()))
        .and_then(|sc| sc.get("nodes"))
        .and_then(|v| v.as_array())
    {
        for rn in scene_nodes {
            if let Some(ni) = rn.as_u64() {
                roots.push(ni as usize);
            }
        }
    }
    if roots.is_empty() {
        let mut is_child = vec![false; nodes.len()];
        for n in nodes {
            if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                for c in ch {
                    if let Some(ci) = c.as_u64() {
                        if (ci as usize) < is_child.len() {
                            is_child[ci as usize] = true;
                        }
                    }
                }
            }
        }
        for (i, &ch) in is_child.iter().enumerate() {
            if !ch {
                roots.push(i);
            }
        }
    }

    fn walk(
        nodes: &[Value],
        ni: usize,
        parent_m: Mat4,
        depth: usize,
        out: &mut Vec<(usize, Mat4)>,
    ) {
        if ni >= nodes.len() || depth > 64 {
            return;
        }
        let node = &nodes[ni];
        let world = parent_m.mul(Mat4::from_node(node));
        if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()) {
            out.push((mi as usize, world));
        }
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for c in children {
                if let Some(ci) = c.as_u64() {
                    walk(nodes, ci as usize, world, depth + 1, out);
                }
            }
        }
    }

    for r in roots {
        walk(nodes, r, Mat4::identity(), 0, &mut instances);
    }
    instances
}

pub fn load_glb(path: &Path) -> Result<(Mesh, SourcePbrSet), String> {
    let data = fs::read(path).map_err(|e| format!("read glb: {e}"))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err("Not a valid binary glTF 2.0 (.glb) file".to_string());
    }
    let mut pos = 12usize;
    let mut json_bytes: &[u8] = &[];
    let mut bin_bytes: &[u8] = &[];
    while pos + 8 <= data.len() {
        let clen = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;
        if pos + clen > data.len() { break; }
        if ctype == 0x4E4F534A { json_bytes = &data[pos..pos + clen]; }
        else if ctype == 0x004E4942 { bin_bytes = &data[pos..pos + clen]; }
        pos += clen;
    }

    let json: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("parse glb json: {e}"))?;

    // v1.1.0: Decode ALL materials[0..N] including normalTexture + scale for Multi-Material -> Single-Atlas PBR baking!
    let mut materials: Vec<SourceMaterialPbr> = Vec::new();
    if let Some(mats) = json.get("materials").and_then(|v| v.as_array()) {
        for mat in mats {
            materials.push(decode_material(&json, bin_bytes, mat));
        }
    }
    if materials.is_empty() {
        let fallback_bc = decode_texture_by_index(&json, bin_bytes, 0);
        materials.push(SourceMaterialPbr {
            base_color: fallback_bc,
            base_color_factor: Vec3::new(1.0, 1.0, 1.0),
            metallic_roughness: None,
            metallic_factor: 0.20,
            roughness_factor: 0.48,
            normal: None,
            normal_scale: 1.0,
            occlusion: None,
        });
    } else if materials.len() == 1 && materials[0].count_maps() == 0 {
        materials[0].base_color = decode_texture_by_index(&json, bin_bytes, 0);
    }

    let pbr_set = SourcePbrSet {
        base_color: materials[0].base_color.clone(),
        metallic_roughness: materials[0].metallic_roughness.clone(),
        normal: materials[0].normal.clone(),
        occlusion: materials[0].occlusion.clone(),
        materials,
    };

    let mut verts = Vec::new();
    let mut colors = Vec::new();
    let mut pbr_mr = Vec::new();
    let mut uvs = Vec::new();
    let mut tris = Vec::new();
    let mut tri_uvs = Vec::new();
    let mut tri_mat_ids = Vec::new();

    if let Some(meshes) = json.get("meshes").and_then(|v| v.as_array()) {
        let mut instances = collect_mesh_instances(&json);
        if instances.is_empty() {
            for mi in 0..meshes.len() {
                instances.push((mi, Mat4::identity()));
            }
        }
        for (mi, world_m) in instances {
            let Some(m) = meshes.get(mi) else { continue };
            let flip_winding = world_m.det3() < 0.0;
            if let Some(prims) = m.get("primitives").and_then(|v| v.as_array()) {
                for prim in prims {
                    let prim_mat_id = prim.get("material").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let mat_ref = pbr_set.material_for(prim_mat_id);
                    let attrs = match prim.get("attributes") { Some(a) => a, None => continue };
                    let pos_acc = match attrs.get("POSITION").and_then(|v| v.as_u64()) { Some(i) => i as usize, None => continue };
                    let (p_slice, v_cnt, _, p_stride) = match get_accessor_slice(&json, bin_bytes, pos_acc) {
                        Some(x) => x, None => continue,
                    };
                    let step_p = if p_stride > 0 { p_stride } else { 12 };
                    let base_v = verts.len();

                    let mut prim_uvs = vec![[0.0f32, 0.0f32]; v_cnt];
                    let has_uv = if let Some(uv_acc) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                        if let Some((uv_slice, uv_cnt, _, uv_stride)) = get_accessor_slice(&json, bin_bytes, uv_acc as usize) {
                            let step_uv = if uv_stride > 0 { uv_stride } else { 8 };
                            for k in 0..uv_cnt.min(v_cnt) {
                                let o = k * step_uv;
                                if o + 8 <= uv_slice.len() {
                                    let u = f32::from_le_bytes([uv_slice[o], uv_slice[o+1], uv_slice[o+2], uv_slice[o+3]]);
                                    let v = f32::from_le_bytes([uv_slice[o+4], uv_slice[o+5], uv_slice[o+6], uv_slice[o+7]]);
                                    prim_uvs[k] = [u, v];
                                }
                            }
                            true
                        } else { false }
                    } else { false };

                    for k in 0..v_cnt {
                        let o = k * step_p;
                        if o + 12 <= p_slice.len() {
                            let x = f32::from_le_bytes([p_slice[o], p_slice[o+1], p_slice[o+2], p_slice[o+3]]);
                            let y = f32::from_le_bytes([p_slice[o+4], p_slice[o+5], p_slice[o+6], p_slice[o+7]]);
                            let z = f32::from_le_bytes([p_slice[o+8], p_slice[o+9], p_slice[o+10], p_slice[o+11]]);
                            verts.push(world_m.transform_point(Vec3::new(x, y, z)));
                            let col = if let Some(mr_mat) = mat_ref {
                                let fac = mr_mat.base_color_factor;
                                if let (true, Some(ref tex)) = (has_uv, &mr_mat.base_color) {
                                    let s = tex.sample_bilinear(prim_uvs[k][0], prim_uvs[k][1]);
                                    Vec3::new((s.x * fac.x).clamp(0.0, 1.0), (s.y * fac.y).clamp(0.0, 1.0), (s.z * fac.z).clamp(0.0, 1.0))
                                } else {
                                    fac
                                }
                            } else {
                                Vec3::new(0.75, 0.76, 0.80)
                            };
                            let mr = if let Some(mr_mat) = mat_ref {
                                if let (true, Some(ref mr_tex)) = (has_uv, &mr_mat.metallic_roughness) {
                                    let s = mr_tex.sample_bilinear(prim_uvs[k][0], prim_uvs[k][1]);
                                    [(s.z * mr_mat.metallic_factor).clamp(0.0, 1.0), (s.y * mr_mat.roughness_factor).clamp(0.04, 1.0)]
                                } else {
                                    [mr_mat.metallic_factor, mr_mat.roughness_factor]
                                }
                            } else {
                                [0.20, 0.48]
                            };
                            colors.push(col);
                            pbr_mr.push(mr);
                            uvs.push(prim_uvs[k]);
                        }
                    }

                    if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                        if let Some((i_slice, i_cnt, ctype, _)) = get_accessor_slice(&json, bin_bytes, idx_acc as usize) {
                            let mut idxs = Vec::with_capacity(i_cnt);
                            if ctype == 5121 {
                                for k in 0..i_cnt {
                                    if k < i_slice.len() {
                                        idxs.push(base_v + i_slice[k] as usize);
                                    }
                                }
                            } else if ctype == 5123 {
                                for k in 0..i_cnt {
                                    let o = k * 2;
                                    if o + 2 <= i_slice.len() {
                                        idxs.push(base_v + u16::from_le_bytes([i_slice[o], i_slice[o+1]]) as usize);
                                    }
                                }
                            } else if ctype == 5125 {
                                for k in 0..i_cnt {
                                    let o = k * 4;
                                    if o + 4 <= i_slice.len() {
                                        idxs.push(base_v + u32::from_le_bytes([i_slice[o], i_slice[o+1], i_slice[o+2], i_slice[o+3]]) as usize);
                                    }
                                }
                            }
                            for tri in idxs.chunks_exact(3) {
                                if tri[0] < verts.len() && tri[1] < verts.len() && tri[2] < verts.len() {
                                    let (a, b, c) = if flip_winding { (tri[0], tri[2], tri[1]) } else { (tri[0], tri[1], tri[2]) };
                                    tris.push(Tri { a, b, c });
                                    tri_uvs.push([a, b, c]);
                                    tri_mat_ids.push(prim_mat_id);
                                }
                            }
                        }
                    } else {
                        for k in (0..v_cnt).step_by(3) {
                            if base_v + k + 2 < verts.len() {
                                let (a, b, c) = if flip_winding {
                                    (base_v + k, base_v + k + 2, base_v + k + 1)
                                } else {
                                    (base_v + k, base_v + k + 1, base_v + k + 2)
                                };
                                tris.push(Tri { a, b, c });
                                tri_uvs.push([a, b, c]);
                                tri_mat_ids.push(prim_mat_id);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((Mesh { verts, colors, pbr_mr, tris, uvs, tri_uvs, tri_mat_ids }, pbr_set))
}
