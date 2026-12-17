# MeshForge-RS v1.1.0 — Reproducible Local CPU Benchmarks

All runs executed **100% offline on CPU** (`AMD Threadripper PRO 7965WX`, 0 GPU, `meshforge_cli` v1.1.0) with full per-LOD independent UV packing and 4-map PBR baking (`2048px` LOD0 / `1024px` LOD1 / `512px` LOD2: Albedo, Tangent Normal, `96^3` Voxel AO, ORM).

> Typical 8–16 thread desktop CPUs complete the same 63K–164K 2K 3-LOD bake in approximately **3–6 seconds**.

## 1. Freshly Verified Stress & Asset Suite (`2026-12-17`)

| Test Asset | Raw Input Tris | LOD0 / LOD1 / LOD2 | Repaired (Degen / Shards) | Non-Manifold | Quad Ratio | Surface RMS | Wall Time |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **3-Material Pod** (`04_multi_material_3parts.glb`) | 50,752 | 8,000 / 4,000 / 1,600 | 0 / 0 (3 mats -> 1 atlas) | 0 | 85.30% | 0.4119% | **1.17 s** (`1,168 ms`) |
| **Textured Suzanne** (`suzanne_textured_ai_63k.glb`) | 62,976 | 5,000 / 2,500 / 1,000 | 0 / 0 | 0 | 81.52% | 0.3478% | **2.20 s** (`2,198 ms`) |
| **Hard-Surface Crate** (`01_hard_surface_scifi_crate.glb`) | 110,592 | 8,000 / 4,000 / 1,600 | 0 / 0 | 0 | 85.75% | 0.4984% | **2.32 s** (`2,321 ms`) |
| **3-Material Mech Assembly** (`mech_helmet_raw.glb`) | 120,704 | 9,999 / 4,999 / 1,999 | 1 / 0 (3 mats -> 1 atlas) | 2 | 81.53% | 0.2416% | **1.91 s** (`1,908 ms`) |
| **Dense + Orphan Shards** (`05_dense_255k_orphan_shards.glb`) | 252,704 | 7,999 / 3,999 / 1,600 | 8 degen / **800 shards** pruned | 0 | 83.91% | 0.1763% | **2.67 s** (`2,673 ms`) |
| **Ultra-Dense 1M+ Scan** (`05_extreme_dense_500k_shards.glb`) | **1,008,416** | 7,999 / 3,999 / 1,600 | 116 degen / **800 shards** pruned | 0 | 83.51% | 0.0811% | **13.81 s** (`13,813 ms`) |

## 2. Prior v1.1.0 Multi-Node Scan Verification Receipts

| Verified Asset | Raw Input | LOD0 / LOD1 / LOD2 | Repaired (Degen / Shards) | Non-Manifold | Surface RMS | Notes | Wall Time |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| **NIH 3D Anatomical Heart** (14 glTF nodes) | 164,119 tris / 14 meshes | 8,000 / 3,999 / 1,599 | 16,180 degen / 118 shards | 0 | 0.3499% | Includes UE5 DirectX `-Y` normal + `96^3` Voxel AO (`std 0.3528`) | **2.11 s** (`2,113 ms`) |
| **3-Material Hard-Surface Assembly** (receipt) | 120,704 tris / 3 mats | 9,999 / 4,999 / 1,999 | 1 degen / 0 shards | 2 | 0.2416% | Unified single-atlas OpenGL normal + ORM | **2.35 s** (`2,348 ms`) |

## Honest Scope Notes
- QEM simplification + normal/convexity quad pairing targets AI-generated props, raw multi-node scans, and hard-surface assemblies — not organic character facial animation edge loops (use Quad Remesher or RetopoFlow for hero deformable faces).
- Both **Community Edition** (`2K`, GPLv3, GitHub Releases) and **MeshForge Prep** (`100%` pure Python, submitted to Blender Extensions) run strictly locally with zero cloud uploads or telemetry.
