mod export;
mod glb_loader;
mod mesh;
mod pbr_bake;
mod quad_retopo;

use std::env;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

use export::{export_glb_full_pbr, export_quad_obj_with_pbr};
use glb_loader::{load_glb, SourcePbrSet};
use mesh::{compute_surface_rms_error_pct, generate_messy_ai_mesh, load_obj, repair_mesh, Mesh};
use pbr_bake::bake_4map_pbr_parallel;
use quad_retopo::{build_quad_dominant_mesh, simplify_hard_surface, unwrap_and_pack_uv};

fn process_single(
    raw: &Mesh,
    src_pbr: Option<&SourcePbrSet>,
    out_dir: &Path,
    target_tris: usize,
    tex_size: usize,
    n_threads: usize,
    flip_y_directx: bool,
    skip_lods: bool,
) -> String {
    let t_total = Instant::now();
    let (raw_verts, raw_tris) = (raw.verts.len(), raw.tris.len());
    let src_maps_loaded = src_pbr.map(|p| p.count_loaded()).unwrap_or(0);

    let t1 = Instant::now();
    let (repaired, removed_degen, pruned_shards, non_manifold_edges) = repair_mesh(raw, 1e-4);
    let repair_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    // Cascading QEM LODs: repaired -> lod0 -> lod1 -> lod2 (~3x faster on 500K-1M+ meshes)
    let mut lod0 = simplify_hard_surface(&repaired, target_tris);
    let mut lod1 = if skip_lods {
        Mesh { verts: Vec::new(), colors: Vec::new(), pbr_mr: Vec::new(), tris: Vec::new(), uvs: Vec::new(), tri_uvs: Vec::new(), tri_mat_ids: Vec::new() }
    } else {
        simplify_hard_surface(&lod0, (target_tris / 2).max(500))
    };
    let mut lod2 = if skip_lods {
        Mesh { verts: Vec::new(), colors: Vec::new(), pbr_mr: Vec::new(), tris: Vec::new(), uvs: Vec::new(), tri_uvs: Vec::new(), tri_mat_ids: Vec::new() }
    } else {
        simplify_hard_surface(&lod1, (target_tris / 5).max(200))
    };
    let retopo_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let uv_eff_pct = unwrap_and_pack_uv(&mut lod0);
    if !skip_lods {
        let _ = unwrap_and_pack_uv(&mut lod1);
        let _ = unwrap_and_pack_uv(&mut lod2);
    }
    let quad_mesh = build_quad_dominant_mesh(&lod0);
    let uv_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let t4 = Instant::now();
    let maps_lod0 = bake_4map_pbr_parallel(&repaired, &lod0, src_pbr, tex_size, n_threads, flip_y_directx);
    let lod1_res = if skip_lods { 0 } else { (tex_size / 2).clamp(256, 2048) };
    let lod2_res = if skip_lods { 0 } else { (tex_size / 4).clamp(128, 1024) };
    // v1.1.0 CRITICAL FIX: Each LOD tier bakes its own UV-aligned & tangent-basis-matched 4-map PBR atlas!
    let maps_lod1 = if skip_lods {
        None
    } else {
        Some(bake_4map_pbr_parallel(&repaired, &lod1, src_pbr, lod1_res, n_threads, false))
    };
    let maps_lod2 = if skip_lods {
        None
    } else {
        Some(bake_4map_pbr_parallel(&repaired, &lod2, src_pbr, lod2_res, n_threads, false))
    };
    let bake_ms = t4.elapsed().as_secs_f64() * 1000.0;

    let t5 = Instant::now();
    let glb_bytes = export_glb_full_pbr(&out_dir.join("clean_game_ready.glb"), &lod0, &maps_lod0).expect("export lod0");
    if let Some(ref m1) = maps_lod1 {
        let _ = export_glb_full_pbr(&out_dir.join("clean_lod1.glb"), &lod1, m1);
    }
    if let Some(ref m2) = maps_lod2 {
        let _ = export_glb_full_pbr(&out_dir.join("clean_lod2.glb"), &lod2, m2);
    }
    let quad_obj_bytes = export_quad_obj_with_pbr(out_dir, &quad_mesh, &maps_lod0).expect("export quad obj");
    let export_ms = t5.elapsed().as_secs_f64() * 1000.0;

    let rms_err_pct = compute_surface_rms_error_pct(&repaired, &lod0);
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    format!(
        "{{\"ok\":true,\"version\":\"1.1.0\",\"threads\":{},\"src_pbr_maps_loaded\":{},\"src_normal_samples\":{},\"normal_space\":\"{}\",\"directx_normal_png\":{},\"raw_verts\":{},\"raw_tris\":{},\"repaired_verts\":{},\"removed_degen\":{},\"pruned_shards\":{},\"non_manifold_edges\":{},\"lod0_tris\":{},\"lod1_tris\":{},\"lod2_tris\":{},\"quad_count\":{},\"leftover_tris\":{},\"quad_ratio_pct\":{:.2},\"uv_efficiency_pct\":{:.2},\"surface_rms_err_pct\":{:.4},\"baked_res\":{},\"lod0_baked_res\":{},\"lod1_baked_res\":{},\"lod2_baked_res\":{},\"ao_mean\":{:.4},\"ao_std\":{:.4},\"pbr_maps\":4,\"baked_texels\":{},\"glb_bytes\":{},\"quad_obj_bytes\":{},\"repair_ms\":{:.2},\"retopo_ms\":{:.2},\"uv_ms\":{:.2},\"bake_ms\":{:.2},\"export_ms\":{:.2},\"total_ms\":{:.2}}}",
        n_threads, src_maps_loaded, maps_lod0.src_normal_samples,
        if flip_y_directx { "directx_ts" } else { "opengl_ts" },
        maps_lod0.normal_dx_png.is_some(),
        raw_verts, raw_tris, repaired.verts.len(), removed_degen, pruned_shards, non_manifold_edges,
        lod0.tris.len(), lod1.tris.len(), lod2.tris.len(),
        quad_mesh.quads.len(), quad_mesh.leftover_tris.len(), quad_mesh.quad_ratio_pct,
        uv_eff_pct, rms_err_pct, tex_size, tex_size, lod1_res, lod2_res,
        maps_lod0.ao_mean, maps_lod0.ao_std, maps_lod0.baked_texels, glb_bytes, quad_obj_bytes,
        repair_ms, retopo_ms, uv_ms, bake_ms, export_ms, total_ms
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut input_obj = String::new();
    let mut input_glb = String::new();
    let mut batch_dir = String::new();
    let mut out_dir = Path::new(".").to_path_buf();
    let mut preset_name = String::new();
    let mut override_tris: Option<usize> = None;
    let mut override_tex: Option<usize> = None;
    let mut override_dx: Option<bool> = None;
    let mut bench_grid: usize = 160;
    let mut skip_lods = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => { preset_name = args[i + 1].clone(); i += 2; }
            "--normal-space" if i + 1 < args.len() => {
                override_dx = Some(args[i + 1].eq_ignore_ascii_case("directx"));
                i += 2;
            }
            "--skip-lods" => { skip_lods = true; i += 1; }
            "--input" if i + 1 < args.len() => { input_obj = args[i + 1].clone(); i += 2; }
            "--input-glb" if i + 1 < args.len() => { input_glb = args[i + 1].clone(); i += 2; }
            "--batch-dir" if i + 1 < args.len() => { batch_dir = args[i + 1].clone(); i += 2; }
            "--out-dir" if i + 1 < args.len() => { out_dir = Path::new(&args[i + 1]).to_path_buf(); i += 2; }
            "--target-tris" if i + 1 < args.len() => { override_tris = args[i + 1].parse().ok(); i += 2; }
            "--tex-size" if i + 1 < args.len() => { override_tex = args[i + 1].parse().ok(); i += 2; }
            "--bench-grid" if i + 1 < args.len() => { bench_grid = args[i + 1].parse().unwrap_or(160); i += 2; }
            _ => { i += 1; }
        }
    }

    let (mut target_tris, mut tex_size, mut flip_y_directx) = match preset_name.as_str() {
        "ue5" => (8000usize, 2048usize, true),
        "unity" => (5000usize, 2048usize, false),
        "blender_subd" => (4000usize, 2048usize, false),
        _ => (5000usize, 2048usize, false),
    };
    if let Some(t) = override_tris { target_tris = t; }
    if let Some(sz) = override_tex { tex_size = sz; }
    if let Some(dx) = override_dx { flip_y_directx = dx; }
    let _ = fs::create_dir_all(&out_dir);
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);

    if !batch_dir.is_empty() {
        let mut processed = 0usize;
        if let Ok(entries) = fs::read_dir(&batch_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh");
                let sub = out_dir.join(format!("{stem}_{ext}"));
                if ext == "glb" {
                    if let Ok((m, pbr)) = load_glb(&p) {
                        let _ = fs::create_dir_all(&sub);
                        let _ = process_single(&m, Some(&pbr), &sub, target_tris, tex_size, n_threads, flip_y_directx, skip_lods);
                        processed += 1;
                    }
                } else if ext == "obj" {
                    if let Ok(m) = load_obj(&p) {
                        let _ = fs::create_dir_all(&sub);
                        let _ = process_single(&m, None, &sub, target_tris, tex_size, n_threads, flip_y_directx, skip_lods);
                        processed += 1;
                    }
                }
            }
        }
        println!("{{\"ok\":true,\"version\":\"1.1.0\",\"batch_processed\":{}}}", processed);
        return;
    }

    if !input_glb.is_empty() {
        let (raw, pbr) = load_glb(Path::new(&input_glb)).expect("load glb");
        println!("{}", process_single(&raw, Some(&pbr), &out_dir, target_tris, tex_size, n_threads, flip_y_directx, skip_lods));
        return;
    }

    let raw = if !input_obj.is_empty() { load_obj(Path::new(&input_obj)).expect("load obj") }
              else { generate_messy_ai_mesh(bench_grid) };
    println!("{}", process_single(&raw, None, &out_dir, target_tris, tex_size, n_threads, flip_y_directx, skip_lods));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb_loader::{SourceMaterialPbr, SourceTexture};
    use crate::mesh::{Tri, Vec3};

    #[test]
    fn test_repair_compacts_orphan_shards_and_zero_non_manifold() {
        let raw = generate_messy_ai_mesh(20);
        let (rep, degen, shards, nm) = repair_mesh(&raw, 1e-4);
        assert_eq!(degen, 200);
        assert_eq!(shards, 250);
        assert_eq!(nm, 0);
        let max_x = rep.verts.iter().map(|v| v.x).fold(f32::MIN, f32::max);
        assert!(max_x < 1.2);
    }

    #[test]
    fn test_distinct_lod_hierarchy_and_high_uv_efficiency() {
        let raw = generate_messy_ai_mesh(40);
        let (rep, _, _, _) = repair_mesh(&raw, 1e-4);
        let mut lod0 = simplify_hard_surface(&rep, 5000);
        let lod1 = simplify_hard_surface(&lod0, 2500);
        let lod2 = simplify_hard_surface(&lod1, 1000);
        assert!(lod0.tris.len() > lod1.tris.len());
        assert!(lod1.tris.len() > lod2.tris.len());
        let uv_eff = unwrap_and_pack_uv(&mut lod0);
        assert!(uv_eff >= 60.0, "UV efficiency must be >=60%, got {:.2}%", uv_eff);
    }

    #[test]
    fn test_quad_dominant_retopology_exceeds_80_pct() {
        let raw = generate_messy_ai_mesh(40);
        let (rep, _, _, _) = repair_mesh(&raw, 1e-4);
        let mut lod0 = simplify_hard_surface(&rep, 4800);
        let _ = unwrap_and_pack_uv(&mut lod0);
        let qm = build_quad_dominant_mesh(&lod0);
        assert!(qm.quad_ratio_pct >= 80.0, "Got quad_ratio_pct={:.2}%", qm.quad_ratio_pct);
        assert!(qm.quads.len() > 1000);
    }

    #[test]
    fn test_4channel_glb_roundtrip_and_tangent_space_normal_blue_dominant() {
        let raw = generate_messy_ai_mesh(16);
        let (rep, _, _, _) = repair_mesh(&raw, 1e-4);
        let mut lod0 = simplify_hard_surface(&rep, 800);
        let _ = unwrap_and_pack_uv(&mut lod0);
        let maps = bake_4map_pbr_parallel(&rep, &lod0, None, 128, 4, true);
        assert!(maps.normal_dx_png.is_some(), "UE5 DirectX option must generate standalone DX normal PNG");
        let tmp = std::env::temp_dir().join("meshforge_v110_4ch_ts.glb");
        let _ = export_glb_full_pbr(&tmp, &lod0, &maps).expect("export");
        let (loaded, pbr) = load_glb(&tmp).expect("load_glb");
        assert_eq!(pbr.count_loaded(), 4, "All 4 PBR maps must decode from GLB!");
        assert_eq!(loaded.tris.len(), lod0.tris.len());
        let n_tex = pbr.normal.unwrap();
        let avg_b: f64 = n_tex.rgb.chunks_exact(3).map(|c| c[2] as f64).sum::<f64>() / (n_tex.width * n_tex.height) as f64;
        assert!(avg_b > 220.0, "Tangent-space normal map must be Z+ blue-dominant (>220), got {:.1}", avg_b);
    }

    #[test]
    fn test_lod1_and_lod2_have_own_uv_aligned_pbr_maps() {
        let raw = generate_messy_ai_mesh(20);
        let out_dir = std::env::temp_dir().join("meshforge_v110_lod_uv_test");
        let _ = fs::remove_dir_all(&out_dir);
        let _ = fs::create_dir_all(&out_dir);
        let report = process_single(&raw, None, &out_dir, 1200, 512, 4, false, false);
        let v: serde_json::Value = serde_json::from_str(&report).expect("valid json");
        assert_eq!(v["version"], "1.1.0");
        assert_eq!(v["lod0_baked_res"], 512);
        assert_eq!(v["lod1_baked_res"], 256);
        assert_eq!(v["lod2_baked_res"], 128);

        let (m0, p0) = load_glb(&out_dir.join("clean_game_ready.glb")).expect("load lod0");
        let (m1, p1) = load_glb(&out_dir.join("clean_lod1.glb")).expect("load lod1");
        let (m2, p2) = load_glb(&out_dir.join("clean_lod2.glb")).expect("load lod2");
        assert_eq!(p0.base_color.as_ref().unwrap().width, 512);
        assert_eq!(p1.base_color.as_ref().unwrap().width, 256, "LOD1 must carry its own 256px UV-aligned atlas!");
        assert_eq!(p2.base_color.as_ref().unwrap().width, 128, "LOD2 must carry its own 128px UV-aligned atlas!");

        // Verify LOD1/LOD2 sampled albedo on +Z face (reddish ~0.84, 0.34, 0.24) actually matches +Z face!
        let check_plus_z_red = |m: &Mesh, bc: &SourceTexture, tag: &str| {
            let mut hits = 0usize;
            let mut r_gt_b = 0usize;
            for (ti, t) in m.tris.iter().enumerate() {
                let c = m.verts[t.a].add(m.verts[t.b]).add(m.verts[t.c]).scale(1.0 / 3.0);
                let n = m.verts[t.b].sub(m.verts[t.a]).cross(m.verts[t.c].sub(m.verts[t.a])).normalize();
                if c.z > 0.90 && n.z > 0.85 {
                    let ui = m.tri_uvs[ti];
                    let uv = [
                        (m.uvs[ui[0]][0] + m.uvs[ui[1]][0] + m.uvs[ui[2]][0]) / 3.0,
                        (m.uvs[ui[0]][1] + m.uvs[ui[1]][1] + m.uvs[ui[2]][1]) / 3.0,
                    ];
                    let col = bc.sample_bilinear(uv[0], uv[1]);
                    hits += 1;
                    if col.x > col.z + 0.25 { r_gt_b += 1; }
                }
            }
            assert!(hits > 5, "{tag}: expected +Z face tris");
            let ratio = r_gt_b as f32 / hits as f32;
            assert!(ratio > 0.85, "{tag}: UV/texture misaligned on +Z face! red-dominant ratio={ratio:.2}");
        };
        check_plus_z_red(&m0, p0.base_color.as_ref().unwrap(), "LOD0");
        check_plus_z_red(&m1, p1.base_color.as_ref().unwrap(), "LOD1");
        check_plus_z_red(&m2, p2.base_color.as_ref().unwrap(), "LOD2");
    }

    #[test]
    fn test_source_normal_map_transferred_to_baked_output() {
        // Flat quad on XY plane facing +Z with UVs [0..1]
        let verts = vec![
            Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0),
        ];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tris = vec![Tri { a: 0, b: 1, c: 2 }, Tri { a: 0, b: 2, c: 3 }];
        let tri_uvs = vec![[0, 1, 2], [0, 2, 3]];
        let high = Mesh {
            verts: verts.clone(),
            colors: vec![Vec3::new(0.8, 0.8, 0.8); 4],
            pbr_mr: vec![[0.1, 0.5]; 4],
            tris: tris.clone(),
            uvs: uvs.clone(),
            tri_uvs: tri_uvs.clone(),
            tri_mat_ids: vec![0, 0],
        };
        let low = high.clone();

        // Strong tilted source normal map: ts = (+0.6, 0.0, +0.8) -> RGB ~ (204, 128, 230)
        let mut nrm_rgb = vec![0u8; 32 * 32 * 3];
        for px in nrm_rgb.chunks_exact_mut(3) {
            px[0] = 204; px[1] = 128; px[2] = 230;
        }
        let src_nrm = SourceTexture { width: 32, height: 32, rgb: nrm_rgb };
        let mat = SourceMaterialPbr {
            base_color: None,
            base_color_factor: Vec3::new(0.8, 0.8, 0.8),
            metallic_roughness: None,
            metallic_factor: 0.1,
            roughness_factor: 0.5,
            normal: Some(src_nrm.clone()),
            normal_scale: 1.0,
            occlusion: None,
        };
        let pbr_set = SourcePbrSet {
            base_color: None,
            metallic_roughness: None,
            normal: Some(src_nrm),
            occlusion: None,
            materials: vec![mat],
        };

        let maps = bake_4map_pbr_parallel(&high, &low, Some(&pbr_set), 64, 2, false);
        assert!(maps.src_normal_samples > 1000, "Source normal map must be actively sampled!");
        let tmp = std::env::temp_dir().join("meshforge_v110_src_nrm.glb");
        export_glb_full_pbr(&tmp, &low, &maps).expect("export");
        let (_, loaded_pbr) = load_glb(&tmp).expect("load");
        let out_n = loaded_pbr.normal.unwrap();
        let center_r = out_n.sample_bilinear(0.5, 0.5).x;
        assert!(center_r > 0.72, "Baked normal must preserve tilted source normal R (>0.72), got {:.3}", center_r);
    }

    #[test]
    fn test_real_geometric_ao_shows_concavity_contrast() {
        // Build an open box cavity (bottom + 4 tall surrounding walls) vs exposed flat top plate
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let mut uvs = Vec::new();
        let mut tri_uvs = Vec::new();
        let mut add_quad = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u0: f32, u1: f32| {
            let b = verts.len();
            verts.extend_from_slice(&[p0, p1, p2, p3]);
            uvs.extend_from_slice(&[[u0, 0.1], [u1, 0.1], [u1, 0.9], [u0, 0.9]]);
            tris.push(Tri { a: b, b: b + 1, c: b + 2 });
            tris.push(Tri { a: b, b: b + 2, c: b + 3 });
            tri_uvs.push([b, b + 1, b + 2]);
            tri_uvs.push([b, b + 2, b + 3]);
        };
        // Deep cavity floor at z=0 surrounded by walls up to z=1.2 (UV x in [0.05..0.45])
        add_quad(Vec3::new(-0.5, -0.5, 0.0), Vec3::new(0.5, -0.5, 0.0), Vec3::new(0.5, 0.5, 0.0), Vec3::new(-0.5, 0.5, 0.0), 0.05, 0.45);
        // 4 enclosing walls around the cavity
        add_quad(Vec3::new(-0.5, -0.5, 0.0), Vec3::new(-0.5, 0.5, 0.0), Vec3::new(-0.5, 0.5, 1.2), Vec3::new(-0.5, -0.5, 1.2), 0.46, 0.48);
        add_quad(Vec3::new(0.5, 0.5, 0.0), Vec3::new(0.5, -0.5, 0.0), Vec3::new(0.5, -0.5, 1.2), Vec3::new(0.5, 0.5, 1.2), 0.48, 0.50);
        add_quad(Vec3::new(-0.5, 0.5, 0.0), Vec3::new(0.5, 0.5, 0.0), Vec3::new(0.5, 0.5, 1.2), Vec3::new(-0.5, 0.5, 1.2), 0.50, 0.52);
        add_quad(Vec3::new(0.5, -0.5, 0.0), Vec3::new(-0.5, -0.5, 0.0), Vec3::new(-0.5, -0.5, 1.2), Vec3::new(0.5, -0.5, 1.2), 0.52, 0.54);
        // Fully exposed open plate at z=1.2 (UV x in [0.60..0.95])
        add_quad(Vec3::new(1.5, -0.5, 1.2), Vec3::new(2.5, -0.5, 1.2), Vec3::new(2.5, 0.5, 1.2), Vec3::new(1.5, 0.5, 1.2), 0.60, 0.95);

        let n = verts.len();
        let mesh = Mesh {
            verts,
            colors: vec![Vec3::new(0.7, 0.7, 0.7); n],
            pbr_mr: vec![[0.1, 0.5]; n],
            tris,
            uvs,
            tri_uvs,
            tri_mat_ids: Vec::new(),
        };
        let maps = bake_4map_pbr_parallel(&mesh, &mesh, None, 128, 4, false);
        let tmp = std::env::temp_dir().join("meshforge_v110_ao_cavity.glb");
        export_glb_full_pbr(&tmp, &mesh, &maps).expect("export");
        let (_, pbr) = load_glb(&tmp).expect("load");
        let ao_tex = pbr.occlusion.unwrap();
        let cavity_ao = ao_tex.sample_bilinear(0.25, 0.5).x;
        let exposed_ao = ao_tex.sample_bilinear(0.78, 0.5).x;
        assert!(
            exposed_ao - cavity_ao > 0.25,
            "Real geometric AO must darken cavity ({cavity_ao:.3}) vs exposed surface ({exposed_ao:.3})!"
        );
    }

    #[test]
    fn test_glb_node_transform_hierarchy_applied() {
        // Minimal GLB with 1 triangle translated by [10, 20, 30] via node transform
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut bin = Vec::new();
        for f in verts { bin.extend_from_slice(&f.to_le_bytes()); }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"translation":[10.0,20.0,30.0],"children":[1]}},{{"scale":[2.0,2.0,2.0],"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}]}}"#,
            bin.len(), bin.len()
        );
        let mut jb = json.into_bytes();
        while jb.len() % 4 != 0 { jb.push(0x20); }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        let tmp = std::env::temp_dir().join("meshforge_v110_node_xform.glb");
        fs::write(&tmp, &glb).expect("write");
        let (m, _) = load_glb(&tmp).expect("load");
        assert_eq!(m.verts.len(), 3);
        assert!((m.verts[0].x - 10.0).abs() < 1e-4 && (m.verts[0].y - 20.0).abs() < 1e-4 && (m.verts[0].z - 30.0).abs() < 1e-4);
        assert!((m.verts[1].x - 12.0).abs() < 1e-4 && (m.verts[2].y - 22.0).abs() < 1e-4);
    }
}
