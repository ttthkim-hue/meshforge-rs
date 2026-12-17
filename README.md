# MeshForge-RS v1.1.0

**1-Click Native Rust AI 3D & 3D Scan Optimization Pipeline for Blender 4.2 LTS – 5.2+**

Turn messy high-poly AI-generated meshes (Meshy, Tripo, Hunyuan3D, Rodin) and raw 3D scans into **game-ready single-atlas PBR assets with 3 independent UV-aligned LODs** in ~2 seconds — 100% locally on CPU, zero cloud uploads, zero network telemetry.

**[Download Free v1.1.0 (Win/Mac/Linux)](https://github.com/ttthkim-hue/meshforge-rs/releases/tag/v1.1.0)** · **[Browser GLB Inspector & Live Benchmarks](https://meshforge-wasm-pseo.pages.dev/)** · **[AI Scan -> UE5 Guide](https://meshforge-wasm-pseo.pages.dev/meshy-tripo-to-ue5.html)** · **[Pro Team ($49/mo)](https://meshforge-wasm-pseo.pages.dev/#pricing)** · **[Free QA Gate CLI](https://github.com/ttthkim-hue/meshforge-qa-gate)**

![MeshForge-RS v1.1.0 16s Offline Demo](assets/meshforge_rs_v110_demo_16s.gif)

![MeshForge-RS v1.1.0 Textured LODs & 2K PBR Showcase](assets/v110_showcase_01_textured_lods_pbr.jpg)

![MeshForge-RS v1.1.0 Multi-Node 164K Scan Repair & 96-Cubed Voxel AO](assets/v110_showcase_02_real_scan_164k_ao.jpg)

![MeshForge-RS v1.1.0 3-Material -> 1 Unified 2K PBR Atlas](assets/v110_showcase_03_hard_surface.jpg)

## What MeshForge-RS Actually Does (Honest Engineering Scope)

MeshForge-RS is a **fast, crash-free game-engine preparation pipeline** built in zero-bloat Rust (~1 MB native binary):

1. **Automated Mesh Repair**: Welds duplicate vertices, strips degenerate/zero-area triangles, prunes floating debris shards, preserves full **glTF 2.0 multi-node TRS transform hierarchies**, and enforces clean manifold topology.
2. **Silhouette-Preserving QEM Simplification + 3-Tier Cascading LODs**: Generates `LOD0`, `LOD1`, and `LOD2` with strict link-condition manifold guards, plus optional greedy quad-paired `.obj` export for lookdev.
3. **Independent Per-LOD UV Packing & 4-Map Single-Atlas PBR Baking**:
   - **Each LOD (`LOD0`, `LOD1`, `LOD2`) bakes its own UV-aligned and tangent-basis-matched 4-map PBR atlas** (`2K -> 1K -> 512px` or `4K -> 2K -> 1K`), eliminating LOD texture misalignment.
   - **Multi-Material -> Single Draw Call**: Samples all source glTF materials (`BaseColor`, `MetallicRoughness`, `Occlusion`, and **source tangent-space `Normal` maps**) into one unified PBR texture set.
   - **Real 16-Ray 96³ Voxel Cone-Marched Ambient Occlusion**: Computes genuine geometric cavity occlusion (not flat white normal-dot approximations).
   - **glTF-Spec OpenGL Normal + Optional DirectX (`-Y`) Normal PNG**: Keeps `.glb` previews shading accurately inside Blender/Unity/Godot while exporting standalone `pbr_normal_dx.png` for Unreal Engine 5.
4. **Non-Blocking Blender N-Panel UI**: Async execution with `ESC` cancel, Live Topology Inspector HUD, and 6 workflow presets.

> **Honest Limitation Note**: MeshForge-RS uses QEM simplification + normal/convexity-scored triangle-to-quad pairing (similar in topology style to decimation + tris-to-quads, paired with automated repair, UV packing, and multi-material PBR baking). It is **not** a curvature-field animation edge-loop retopologizer (for deformable hero character facial loops, use Quad Remesher or manual RetopoFlow).

## Verified v1.1.0 Benchmarks (Real Meshes, Local CPU)

| Asset (Public / Standard Test) | Raw Input | Output LOD0 / LOD1 / LOD2 | Repair & Topology | Surface RMS | PBR Bake (Per-LOD) | Total Wall Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Textured Suzanne (High-Poly GLB)** | 62,976 tris / 188,642 verts | 5,000 / 2,500 / 1,000 tris | 81.5% quads, **0** non-manifold | **0.35%** | 2K / 1K / 512px (4-map) | **1.90 s** |
| **NIH 3D Visible Human Heart (14-Node Scan)** | 164,119 tris / 14 meshes | 8,000 / 3,999 / 1,599 tris | 16,180 degen & 118 shards pruned, **0** non-manifold | **0.35%** | 2K / 1K / 512px + DX Normal + Voxel AO (`std 0.35`) | **2.11 s** |
| **3-Material Hard-Surface Assembly** | 120,704 tris / 3 materials | 9,999 / 4,999 / 1,999 tris | 81.5% quads, 2 non-manifold, single draw-call atlas | **0.24%** | 2K / 1K / 512px Single Atlas | **2.35 s** |

*Benchmark hardware note: Measured on AMD Threadripper PRO 7965WX (48 CPU threads, CPU-only, 0 GPU). Typical 8–16 thread desktop CPUs complete the same 2K 3-LOD pipeline in ~3–6 s. Full 8-asset reproducible stress matrix (up to 1M+ tris): [BENCHMARKS.md](BENCHMARKS.md).*

## Editions

| Capability | Community Edition (Free · GPLv3) | Indie Pro ($29 · Superhive) | Studio 5-Seat ($99 · Superhive) | Pro Team ($49/mo · Paddle) |
| :--- | :---: | :---: | :---: | :---: |
| 100% Offline, Zero Network / Zero DRM | Included | Included | Included | Included |
| Mesh Repair + Multi-Node glTF Hierarchy | Included | Included | Included | Included |
| 3-Tier Independently Baked LODs (`LOD0/1/2`) | Included | Included | Included | Included |
| Multi-Material -> Single-Atlas 4-Map PBR + Voxel AO | Up to 2K (2048px) | Up to **4K (4096px)** | Up to **4K (4096px)** | Up to **4K (4096px)** |
| 6 One-Click Presets + Topology Inspector HUD | Included | Included | Included | Included |
| Batch `.glb`/`.obj` Folder Pipeline (N-Panel & CLI) | — | **Included** | **Included** | **Included** |
| 4-Tool Headless MCP Server (Automation / CI) | — | **Included** | **Included** | **Included** |
| Commercial Seats & Support | Personal / OSS | 1 Commercial Seat | 5 Seats + Priority | Team + Invoice VAT/GST |

## Building from Source

```bash
cd engine_rs
cargo test --release
cargo build --release
```

## Installation in Blender (4.2 LTS – 5.2+)

1. Download the single-platform `.zip` matching your OS (`windows_x64`, `macos_arm64`, or `linux_x64`).
2. In Blender: `Edit -> Preferences -> Get Extensions -> Install from Disk...` (or drag and drop the `.zip` into Blender).
3. Press `N` in the 3D Viewport and open the **MeshForge** tab.

## License

Blender Extension bridge (`blender_extension/`) and core Rust source are licensed under **GPL-3.0-or-later**.

## Links

- **MeshForge Studio Hub (Pro Team, Visual Proof & Browser GLB Preflight)**: https://meshforge-wasm-pseo.pages.dev/
- **MeshForge Prep (100% Pure-Python Edition)**: Submitted to Blender Extensions (`extensions.blender.org`, Awaiting Review)
- **Full Reproducible CPU Benchmarks (including 252K & 1M+ stress runs)**: [BENCHMARKS.md](BENCHMARKS.md)
- **Free 10-Gate GLB/OBJ QA CLI (`meshforge_qa_gate`)**: https://github.com/ttthkim-hue/meshforge-qa-gate
