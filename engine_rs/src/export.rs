use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use crate::mesh::{compute_smooth_vertex_normals, Mesh, Vec3};
use crate::pbr_bake::{compute_tri_tbn, BakedPbrMaps};
use crate::quad_retopo::QuadMesh;

// v0.8.0: Binary glTF 2.0 (.glb) Writer with Smooth Vertex Normals + Gram-Schmidt Orthogonalized Tangents + 4-Map Tangent-Space PBR!
pub fn export_glb_full_pbr(path: &Path, mesh: &Mesh, maps: &BakedPbrMaps) -> Result<usize, String> {
    let vcount = mesh.tris.len() * 3;
    let smooth_nrms = compute_smooth_vertex_normals(mesh);
    let mut pos_bin = Vec::with_capacity(vcount * 12);
    let mut nrm_bin = Vec::with_capacity(vcount * 12);
    let mut tan_bin = Vec::with_capacity(vcount * 16);
    let mut uv_bin = Vec::with_capacity(vcount * 8);
    let mut idx_bin = Vec::with_capacity(vcount * 4);
    let mut bmin = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut bmax = Vec3::new(f32::MIN, f32::MIN, f32::MIN);

    for (ti, t) in mesh.tris.iter().enumerate() {
        let ui = mesh.tri_uvs[ti];
        let v_ids = [t.a, t.b, t.c];
        let verts3 = [mesh.verts[t.a], mesh.verts[t.b], mesh.verts[t.c]];
        let uvs3 = [mesh.uvs[ui[0]], mesh.uvs[ui[1]], mesh.uvs[ui[2]]];
        let (tri_t, _bitan, _fnrm, handedness) = compute_tri_tbn(verts3[0], verts3[1], verts3[2], uvs3[0], uvs3[1], uvs3[2]);

        for k in 0..3 {
            let v = verts3[k];
            let uv = uvs3[k];
            let nrm = smooth_nrms[v_ids[k]];
            // Gram-Schmidt orthogonalize tangent against smooth vertex normal (matches pbr_bake.rs 100%)
            let tan = tri_t.sub(nrm.scale(nrm.dot(tri_t))).normalize();
            bmin.x = bmin.x.min(v.x); bmin.y = bmin.y.min(v.y); bmin.z = bmin.z.min(v.z);
            bmax.x = bmax.x.max(v.x); bmax.y = bmax.y.max(v.y); bmax.z = bmax.z.max(v.z);
            pos_bin.extend_from_slice(&v.x.to_le_bytes());
            pos_bin.extend_from_slice(&v.y.to_le_bytes());
            pos_bin.extend_from_slice(&v.z.to_le_bytes());
            nrm_bin.extend_from_slice(&nrm.x.to_le_bytes());
            nrm_bin.extend_from_slice(&nrm.y.to_le_bytes());
            nrm_bin.extend_from_slice(&nrm.z.to_le_bytes());
            tan_bin.extend_from_slice(&tan.x.to_le_bytes());
            tan_bin.extend_from_slice(&tan.y.to_le_bytes());
            tan_bin.extend_from_slice(&tan.z.to_le_bytes());
            tan_bin.extend_from_slice(&handedness.to_le_bytes());
            uv_bin.extend_from_slice(&uv[0].to_le_bytes());
            uv_bin.extend_from_slice(&uv[1].to_le_bytes());
            idx_bin.extend_from_slice(&((ti * 3 + k) as u32).to_le_bytes());
        }
    }

    let mut bin = Vec::new();
    let pad4 = |b: &mut Vec<u8>| { while b.len() % 4 != 0 { b.push(0); } };
    let pos_off = 0; let pos_len = pos_bin.len(); bin.extend_from_slice(&pos_bin); pad4(&mut bin);
    let nrm_off = bin.len(); let nrm_len = nrm_bin.len(); bin.extend_from_slice(&nrm_bin); pad4(&mut bin);
    let tan_off = bin.len(); let tan_len = tan_bin.len(); bin.extend_from_slice(&tan_bin); pad4(&mut bin);
    let uv_off = bin.len(); let uv_len = uv_bin.len(); bin.extend_from_slice(&uv_bin); pad4(&mut bin);
    let idx_off = bin.len(); let idx_len = idx_bin.len(); bin.extend_from_slice(&idx_bin); pad4(&mut bin);
    let alb_off = bin.len(); let alb_len = maps.albedo_png.len(); bin.extend_from_slice(&maps.albedo_png); pad4(&mut bin);
    let nrm_img_off = bin.len(); let nrm_img_len = maps.normal_png.len(); bin.extend_from_slice(&maps.normal_png); pad4(&mut bin);
    let orm_off = bin.len(); let orm_len = maps.orm_png.len(); bin.extend_from_slice(&maps.orm_png); pad4(&mut bin);
    let ao_off = bin.len(); let ao_len = maps.ao_png.len(); bin.extend_from_slice(&maps.ao_png); pad4(&mut bin);

    let json_str = format!(
        r#"{{"asset":{{"version":"2.0","generator":"MeshForge-RS 1.1.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"MeshForge_GameReady"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TANGENT":2,"TEXCOORD_0":3}},"indices":4,"material":0}}]}}],"materials":[{{"name":"MeshForge_PBR_4Map_TS","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicRoughnessTexture":{{"index":2}},"metallicFactor":1.0,"roughnessFactor":1.0}},"normalTexture":{{"index":1}},"occlusionTexture":{{"index":3}}}}],"textures":[{{"source":0}},{{"source":1}},{{"source":2}},{{"source":3}}],"images":[{{"bufferView":5,"mimeType":"image/png"}},{{"bufferView":6,"mimeType":"image/png"}},{{"bufferView":7,"mimeType":"image/png"}},{{"bufferView":8,"mimeType":"image/png"}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}},{{"buffer":0,"byteOffset":{},"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{:.6},{:.6},{:.6}],"max":[{:.6},{:.6},{:.6}]}},{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC4"}},{{"bufferView":3,"componentType":5126,"count":{},"type":"VEC2"}},{{"bufferView":4,"componentType":5125,"count":{},"type":"SCALAR"}}]}}"#,
        bin.len(), pos_off, pos_len, nrm_off, nrm_len, tan_off, tan_len, uv_off, uv_len, idx_off, idx_len,
        alb_off, alb_len, nrm_img_off, nrm_img_len, orm_off, orm_len, ao_off, ao_len,
        vcount, bmin.x, bmin.y, bmin.z, bmax.x, bmax.y, bmax.z, vcount, vcount, vcount, vcount
    );
    let mut jb = json_str.into_bytes();
    while jb.len() % 4 != 0 { jb.push(0x20); }

    let total_len = 12 + 8 + jb.len() + 8 + bin.len();
    let f = File::create(path).map_err(|e| format!("create glb: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(b"glTF").ok();
    w.write_all(&2u32.to_le_bytes()).ok();
    w.write_all(&(total_len as u32).to_le_bytes()).ok();
    w.write_all(&(jb.len() as u32).to_le_bytes()).ok();
    w.write_all(&0x4E4F534Au32.to_le_bytes()).ok();
    w.write_all(&jb).ok();
    w.write_all(&(bin.len() as u32).to_le_bytes()).ok();
    w.write_all(&0x004E4942u32.to_le_bytes()).ok();
    w.write_all(&bin).ok();
    Ok(total_len)
}

pub fn export_quad_obj_with_pbr(out_dir: &Path, qm: &QuadMesh, maps: &BakedPbrMaps) -> Result<usize, String> {
    fs::write(out_dir.join("pbr_albedo.png"), &maps.albedo_png).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("pbr_normal_ts.png"), &maps.normal_png).map_err(|e| e.to_string())?;
    if let Some(ref dx_png) = maps.normal_dx_png {
        fs::write(out_dir.join("pbr_normal_dx.png"), dx_png).map_err(|e| e.to_string())?;
    }
    fs::write(out_dir.join("pbr_orm.png"), &maps.orm_png).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("pbr_ao.png"), &maps.ao_png).map_err(|e| e.to_string())?;

    let mtl = "newmtl MeshForge_Quad_PBR\nKd 1.0 1.0 1.0\nmap_Kd pbr_albedo.png\nmap_Bump pbr_normal_ts.png\nmap_Pr pbr_orm.png\n";
    fs::write(out_dir.join("clean_quad_retopo.mtl"), mtl).map_err(|e| e.to_string())?;

    let obj_path = out_dir.join("clean_quad_retopo.obj");
    let f = File::create(&obj_path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    writeln!(w, "# MeshForge-RS 1.1.0 Quad-Dominant Retopology Output").ok();
    writeln!(w, "mtllib clean_quad_retopo.mtl").ok();
    writeln!(w, "o MeshForge_QuadMesh").ok();
    writeln!(w, "usemtl MeshForge_Quad_PBR").ok();
    for v in &qm.verts {
        writeln!(w, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).ok();
    }
    for uv in &qm.uvs {
        // OBJ V coordinate is bottom-up (1.0 - glTF_v)
        writeln!(w, "vt {:.6} {:.6}", uv[0], 1.0 - uv[1]).ok();
    }
    for (i, q) in qm.quads.iter().enumerate() {
        let u = qm.quad_uvs[i];
        writeln!(w, "f {}/{} {}/{} {}/{} {}/{}", q.a + 1, u[0] + 1, q.b + 1, u[1] + 1, q.c + 1, u[2] + 1, q.d + 1, u[3] + 1).ok();
    }
    for (i, t) in qm.leftover_tris.iter().enumerate() {
        let u = qm.tri_uvs[i];
        writeln!(w, "f {}/{} {}/{} {}/{}", t.a + 1, u[0] + 1, t.b + 1, u[1] + 1, t.c + 1, u[2] + 1).ok();
    }
    w.flush().ok();
    Ok(fs::metadata(&obj_path).map(|m| m.len() as usize).unwrap_or(0))
}
