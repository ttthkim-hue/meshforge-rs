import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import bpy
import bmesh


VERSION_STR = "1.1.0"
# "COMMUNITY" = 100% free, zero-paywall, zero-network Blender Extensions build
# "PRO"       = Superhive Pro/Studio build (4K PBR, Batch Folder Pipeline, MCP bundle — unlocked out of the box)
EDITION_MODE = "COMMUNITY"


def _is_pro_edition() -> bool:
    return EDITION_MODE == "PRO" or os.environ.get("MESHFORGE_PRO_DEV", "") == "1"


def _find_cli_binary() -> Path:
    env_bin = os.environ.get("MESHFORGE_CLI_PATH", "").strip()
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    exe_name = "meshforge_cli.exe" if platform.system() == "Windows" else "meshforge_cli"
    ext_dir = Path(__file__).resolve().parent
    for cand in [
        ext_dir / "bin" / exe_name,
        ext_dir.parent / "engine_rs" / "target" / "release" / exe_name,
    ]:
        if cand.exists():
            return cand
    return ext_dir.parent / "engine_rs" / "target" / "release" / exe_name


def _move_objects_to_collection(objs, coll, hide_viewport: bool = False):
    for o in objs:
        for existing in list(o.users_collection):
            existing.objects.unlink(o)
        coll.objects.link(o)
        if hide_viewport:
            o.hide_set(True)


def _inspect_mesh_topology(obj) -> dict:
    """Fast live topology audit for the active mesh object."""
    if not obj or obj.type != "MESH" or not obj.data:
        return {"ok": False}
    me = obj.data
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_polys == 0:
        return {
            "ok": True, "verts": n_verts, "polys": 0, "tris": 0,
            "quads": 0, "quad_pct": 0.0, "ngons": 0, "non_manifold": 0,
        }
    tris = 0
    quads = 0
    ngons = 0
    for p in me.polygons:
        lv = p.loop_total
        if lv == 3:
            tris += 1
        elif lv == 4:
            quads += 1
        else:
            ngons += 1
    non_manifold = -1
    if n_polys <= 180000:
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        finally:
            bm.free()
    quad_pct = round(100.0 * quads / max(1, n_polys), 1)
    return {
        "ok": True,
        "verts": n_verts,
        "polys": n_polys,
        "tris": tris + quads * 2 + ngons * 3,
        "quads": quads,
        "quad_pct": quad_pct,
        "ngons": ngons,
        "non_manifold": non_manifold,
    }


def _tex_size_items(_self, _context):
    items = [
        ("1024", "1K (1024px)", "Fast 1K single-atlas PBR maps"),
        ("2048", "2K (2048px)", "Game-ready 2K single-atlas PBR maps"),
    ]
    if _is_pro_edition():
        items.append(("4096", "4K (4096px)", "High-resolution 4K hero PBR atlas"))
    return items


def _build_cli_args(cli: Path, props, out_dir: Path, in_glb: Path) -> list[str]:
    effective_tex = props.tex_size
    if not _is_pro_edition() and int(effective_tex) > 2048:
        effective_tex = "2048"
    cmd = [str(cli), "--input-glb", str(in_glb), "--out-dir", str(out_dir)]
    if props.preset == "AI_SCAN_UE5":
        cmd += ["--preset", "ue5", "--tex-size", effective_tex]
    elif props.preset == "GAME_PROP_5K":
        cmd += ["--preset", "unity", "--tex-size", effective_tex]
    elif props.preset == "HERO_ASSET_15K":
        cmd += ["--target-tris", "15000", "--tex-size", effective_tex]
    elif props.preset == "HARD_SURFACE_10K":
        cmd += ["--target-tris", "10000", "--tex-size", effective_tex]
    elif props.preset == "BLENDER_QUAD_4K":
        cmd += ["--preset", "blender_subd", "--tex-size", effective_tex]
    else:
        cmd += ["--target-tris", str(props.target_tris), "--tex-size", effective_tex]
    if not props.import_lods:
        cmd.append("--skip-lods")
    return cmd


class MeshForgeProperties(bpy.types.PropertyGroup):
    preset: bpy.props.EnumProperty(
        name="Workflow Preset",
        items=[
            ("AI_SCAN_UE5", "AI 3D -> UE5 (8K LOD0 + DX Normal)", "8K LOD0, 3-tier LODs, glTF + DirectX normal PNG for Unreal Engine 5"),
            ("GAME_PROP_5K", "Game Prop -> Unity/Godot (5K LOD0)", "5K LOD0, OpenGL tangent-space normal, 3-tier LODs"),
            ("HERO_ASSET_15K", "Hero Asset / Character Prop (15K)", "High-detail 15K LOD0 for hero props & detailed scans"),
            ("HARD_SURFACE_10K", "Hard-Surface / Mech / Prop (10K)", "Balanced 10K LOD0 preserving sharp silhouettes"),
            ("BLENDER_QUAD_4K", "Quad-Paired Lookdev (4K Budget)", "Compact 4K triangle-budget quad-paired mesh for Blender lookdev"),
            ("CUSTOM", "Custom Poly Budget", "Use manual triangle budget and PBR resolution"),
        ],
        default="AI_SCAN_UE5",
    )
    target_tris: bpy.props.IntProperty(name="Target LOD0 Tris", default=7500, min=200, max=200000)
    tex_size: bpy.props.EnumProperty(
        name="PBR Atlas Size",
        items=_tex_size_items,
        default=1,
    )
    import_mode: bpy.props.EnumProperty(
        name="Import Mode",
        items=[
            ("GLB_PBR", "Game-Ready 4-Map GLB", "Import single-atlas PBR GLB (LOD0 + optional LOD1/LOD2)"),
            ("QUAD_OBJ", "Quad-Paired OBJ + PBR", "Import quad-paired OBJ mesh with baked 4-map PNG textures"),
            ("BOTH", "Both (GLB + Quad OBJ)", "Import both game-ready GLB and quad-paired OBJ"),
        ],
        default="GLB_PBR",
    )
    import_lods: bpy.props.BoolProperty(
        name="Generate 3-Tier LODs (LOD0/1/2)",
        description="Bake and import UV-aligned LOD1 and LOD2 alongside LOD0 into a MeshForge collection",
        default=True,
    )
    hide_original: bpy.props.BoolProperty(
        name="Hide Original Mesh",
        description="Hide raw source mesh after importing the optimized asset",
        default=True,
    )
    batch_input_dir: bpy.props.StringProperty(
        name="Batch Input Folder",
        description="Folder containing .glb/.obj AI meshes to batch-optimize",
        default="",
        subtype="DIR_PATH",
    )
    batch_output_dir: bpy.props.StringProperty(
        name="Batch Output Folder",
        description="Destination folder for batch-optimized LODs & PBR atlases",
        default="",
        subtype="DIR_PATH",
    )
    is_running: bpy.props.BoolProperty(name="Running", default=False)
    hud_audit_text: bpy.props.StringProperty(name="Topology HUD", default="Click Inspect to audit selected mesh")
    last_delta_text: bpy.props.StringProperty(name="Before/After Delta", default="No optimization run yet")
    last_summary: bpy.props.StringProperty(name="Last Run", default=f"Ready (v{VERSION_STR} Offline Rust)")


class MESHFORGE_OT_inspect_topology(bpy.types.Operator):
    """Run fast live topology inspection on the active mesh object."""

    bl_idname = "meshforge.inspect_topology"
    bl_label = "Inspect Topology"

    def execute(self, context):
        props = context.scene.meshforge_props
        obj = context.active_object
        info = _inspect_mesh_topology(obj)
        if not info.get("ok"):
            self.report({"WARNING"}, "Select a Mesh object to inspect")
            return {"CANCELLED"}
        nm = "skip(>180K)" if info["non_manifold"] < 0 else str(info["non_manifold"])
        props.hud_audit_text = (
            f"{obj.name}: {info['polys']:,} faces | Quad {info['quad_pct']}% | "
            f"NGon {info['ngons']} | Non-Manifold {nm}"
        )
        self.report({"INFO"}, props.hud_audit_text)
        return {"FINISHED"}


class MESHFORGE_OT_toggle_wireframe(bpy.types.Operator):
    """Toggle wireframe overlay on active object for instant topology review."""

    bl_idname = "meshforge.toggle_wireframe"
    bl_label = "Toggle Wireframe"

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            self.report({"WARNING"}, "Select a Mesh object first")
            return {"CANCELLED"}
        obj.show_wire = not obj.show_wire
        obj.show_all_edges = obj.show_wire
        return {"FINISHED"}


class MESHFORGE_OT_run_1s_clean(bpy.types.Operator):
    """Non-blocking async modal operator: runs native Rust CLI in background with ESC cancel support."""

    bl_idname = "meshforge.run_1s_clean"
    bl_label = "1-Click Optimize & Bake Atlas"
    bl_options = {"REGISTER"}

    _timer = None
    _proc = None
    _tmp_dir: Path | None = None
    _out_dir: Path | None = None
    _src_obj_name: str = ""
    _t0: float = 0.0

    def _cleanup(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._tmp_dir and self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        self._tmp_dir = None
        self._proc = None
        context.scene.meshforge_props.is_running = False
        context.workspace.status_text_set(None)

    def invoke(self, context, event):
        props = context.scene.meshforge_props
        if props.is_running:
            self.report({"WARNING"}, "MeshForge-RS is already running (press ESC to cancel)")
            return {"CANCELLED"}
        obj = context.active_object
        if not obj or obj.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object first")
            return {"CANCELLED"}
        cli = _find_cli_binary()
        if not cli.exists():
            self.report({"ERROR"}, f"MeshForge-RS engine not found: {cli}")
            return {"CANCELLED"}

        self._src_obj_name = obj.name
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="meshforge_async_"))
        in_glb = self._tmp_dir / "input_textured.glb"
        self._out_dir = self._tmp_dir / "out"
        self._out_dir.mkdir(parents=True, exist_ok=True)

        prev_selected = list(context.selected_objects)
        prev_active = context.view_layer.objects.active
        try:
            for o in prev_selected:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            bpy.ops.export_scene.gltf(
                filepath=str(in_glb),
                use_selection=True,
                export_format="GLB",
                export_texcoords=True,
                export_materials="EXPORT",
            )
        except Exception as exc:
            self.report({"ERROR"}, f"GLB export failed: {exc}")
            self._cleanup(context)
            return {"CANCELLED"}
        finally:
            obj.select_set(False)
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active

        try:
            cmd = _build_cli_args(cli, props, self._out_dir, in_glb)
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if platform.system() == "Windows" else 0
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creation_flags,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Failed to launch engine: {exc}")
            self._cleanup(context)
            return {"CANCELLED"}
        self._t0 = time.time()
        props.is_running = True
        props.last_summary = "Running native Rust engine... (ESC to cancel)"
        self._timer = context.window_manager.event_timer_add(0.15, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.meshforge_props
        if event.type == "ESC":
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
            props.last_summary = "Cancelled by user (ESC)"
            self.report({"WARNING"}, "MeshForge-RS cancelled by user")
            self._cleanup(context)
            return {"CANCELLED"}

        if event.type == "TIMER" and self._proc is not None:
            elapsed = time.time() - self._t0
            context.workspace.status_text_set(f"MeshForge-RS v{VERSION_STR}: Optimizing ({elapsed:.1f}s) — ESC to cancel")
            rc = self._proc.poll()
            if rc is None:
                if elapsed > 180.0:
                    self._proc.terminate()
                    props.last_summary = "Timed out (>180s)"
                    self.report({"ERROR"}, "MeshForge-RS timed out after 180s")
                    self._cleanup(context)
                    return {"CANCELLED"}
                return {"PASS_THROUGH"}

            stdout, stderr = self._proc.communicate()
            if rc != 0:
                props.last_summary = f"Error (rc={rc})"
                self.report({"ERROR"}, f"Engine failed: {(stderr or '')[:160]}")
                self._cleanup(context)
                return {"CANCELLED"}

            lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
            try:
                stats = json.loads(lines[-1]) if lines else {}
            except json.JSONDecodeError:
                props.last_summary = "Engine returned malformed telemetry"
                self.report({"ERROR"}, "MeshForge-RS returned unexpected output")
                self._cleanup(context)
                return {"CANCELLED"}

            try:
                src_name = self._src_obj_name
                coll_name = f"MeshForge_{src_name}"
                coll = bpy.data.collections.get(coll_name) or bpy.data.collections.new(coll_name)
                if coll.name not in context.scene.collection.children:
                    context.scene.collection.children.link(coll)

                out_dir = self._out_dir
                if props.import_mode in ("GLB_PBR", "BOTH") and out_dir:
                    before = set(bpy.data.objects)
                    bpy.ops.import_scene.gltf(filepath=str(out_dir / "clean_game_ready.glb"))
                    new_lod0 = [o for o in bpy.data.objects if o not in before]
                    for o in new_lod0:
                        o.name = f"{src_name}_LOD0"
                    _move_objects_to_collection(new_lod0, coll, hide_viewport=False)

                    if props.import_lods:
                        for lod_tag, fname in (("LOD1", "clean_lod1.glb"), ("LOD2", "clean_lod2.glb")):
                            lod_file = out_dir / fname
                            if lod_file.exists():
                                before_lod = set(bpy.data.objects)
                                bpy.ops.import_scene.gltf(filepath=str(lod_file))
                                new_lod = [o for o in bpy.data.objects if o not in before_lod]
                                for o in new_lod:
                                    o.name = f"{src_name}_{lod_tag}"
                                _move_objects_to_collection(new_lod, coll, hide_viewport=True)

                if props.import_mode in ("QUAD_OBJ", "BOTH") and out_dir:
                    quad_obj = out_dir / "clean_quad_retopo.obj"
                    if quad_obj.exists():
                        before_q = set(bpy.data.objects)
                        bpy.ops.wm.obj_import(filepath=str(quad_obj))
                        new_q = [o for o in bpy.data.objects if o not in before_q]
                        for o in new_q:
                            o.name = f"{src_name}_QuadPaired"
                        _move_objects_to_collection(new_q, coll, hide_viewport=False)

                src_obj = bpy.data.objects.get(src_name)
                if src_obj and props.hide_original:
                    src_obj.hide_set(True)

                raw_t = int(stats.get("raw_tris", 0))
                lod0_t = int(stats.get("lod0_tris", 0))
                red_pct = round(100.0 * (1.0 - lod0_t / max(1, raw_t)), 1)
                props.last_delta_text = (
                    f"Raw {raw_t:,} -> LOD0 {lod0_t:,} (-{red_pct}%) | "
                    f"Non-Manifold {stats.get('non_manifold_edges', 0)}"
                )
                summary = (
                    f"{stats.get('total_ms', 0):.0f}ms | Quad {stats.get('quad_ratio_pct', 0)}% | "
                    f"RMS {stats.get('surface_rms_err_pct', 0)}% | {stats.get('baked_res', 0)}px PBR"
                )
                props.last_summary = summary
                self.report({"INFO"}, f"MeshForge-RS v{VERSION_STR}: {summary}")
                return {"FINISHED"}
            except Exception as exc:
                props.last_summary = f"Import error: {exc}"
                self.report({"ERROR"}, f"Import failed: {exc}")
                return {"CANCELLED"}
            finally:
                self._cleanup(context)

        return {"PASS_THROUGH"}


class MESHFORGE_OT_run_batch_folder(bpy.types.Operator):
    """Batch optimize a folder of .glb/.obj meshes into LODs + single-atlas PBR."""

    bl_idname = "meshforge.run_batch_folder"
    bl_label = "Batch Optimize Folder"

    def execute(self, context):
        props = context.scene.meshforge_props
        cli = _find_cli_binary()
        if not cli.exists():
            self.report({"ERROR"}, f"Engine binary not found: {cli}")
            return {"CANCELLED"}

        raw_in = bpy.path.abspath(props.batch_input_dir).strip()
        if not raw_in:
            self.report({"ERROR"}, "Select a valid Batch Input Folder first")
            return {"CANCELLED"}
        in_dir = Path(raw_in).resolve()
        if not in_dir.is_dir():
            self.report({"ERROR"}, "Batch Input Folder does not exist")
            return {"CANCELLED"}

        raw_out = bpy.path.abspath(props.batch_output_dir).strip()
        out_root = Path(raw_out).resolve() if raw_out else (in_dir / "meshforge_out")
        out_root.mkdir(parents=True, exist_ok=True)

        files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in (".glb", ".obj")])
        if not files:
            self.report({"WARNING"}, "No .glb or .obj files found in input folder")
            return {"CANCELLED"}

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if platform.system() == "Windows" else 0
        ok_cnt = 0
        t0 = time.time()
        for f in files:
            sub_out = out_root / f"{f.stem}_{f.suffix.lstrip('.').lower()}"
            sub_out.mkdir(parents=True, exist_ok=True)
            cmd = _build_cli_args(cli, props, sub_out, f)
            if f.suffix.lower() == ".obj":
                cmd = [c if c != "--input-glb" else "--input" for c in cmd]
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180, creationflags=creation_flags)
                if cp.returncode == 0:
                    ok_cnt += 1
            except subprocess.TimeoutExpired:
                continue

        elapsed = time.time() - t0
        props.last_summary = f"[BATCH] {ok_cnt}/{len(files)} meshes done in {elapsed:.1f}s"
        self.report({"INFO"}, props.last_summary)
        return {"FINISHED"}


class MESHFORGE_PT_panel(bpy.types.Panel):
    bl_label = f"MeshForge-RS {VERSION_STR}"
    bl_idname = "MESHFORGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MeshForge"

    def draw(self, context):
        layout = self.layout
        props = context.scene.meshforge_props

        hud_box = layout.box()
        hud_box.label(text="Topology Inspector", icon="MESH_DATA")
        hrow = hud_box.row(align=True)
        hrow.operator("meshforge.inspect_topology", icon="VIEWZOOM")
        hrow.operator("meshforge.toggle_wireframe", icon="SHADING_WIRE")
        hud_box.label(text=props.hud_audit_text)

        layout.prop(props, "preset")
        if props.preset == "CUSTOM":
            layout.prop(props, "target_tris")
        layout.prop(props, "tex_size")
        layout.prop(props, "import_mode")
        layout.prop(props, "import_lods")
        layout.prop(props, "hide_original")

        run_row = layout.row()
        run_row.scale_y = 1.35
        run_row.enabled = not props.is_running
        run_row.operator("meshforge.run_1s_clean", icon="MOD_REMESH")

        if _is_pro_edition():
            batch_box = layout.box()
            batch_box.label(text="Batch Folder Pipeline", icon="FILE_FOLDER")
            batch_box.prop(props, "batch_input_dir", text="In")
            batch_box.prop(props, "batch_output_dir", text="Out")
            batch_box.operator("meshforge.run_batch_folder", icon="PLAY")

        box = layout.box()
        box.label(text="Before / After Telemetry:", icon="INFO")
        box.label(text=props.last_delta_text)
        box.label(text=props.last_summary)


_BASE_CLASSES = (
    MeshForgeProperties,
    MESHFORGE_OT_inspect_topology,
    MESHFORGE_OT_toggle_wireframe,
    MESHFORGE_OT_run_1s_clean,
    MESHFORGE_PT_panel,
)


def _active_classes():
    if _is_pro_edition():
        return _BASE_CLASSES[:-1] + (MESHFORGE_OT_run_batch_folder, MESHFORGE_PT_panel)
    return _BASE_CLASSES


def register():
    for c in _active_classes():
        bpy.utils.register_class(c)
    bpy.types.Scene.meshforge_props = bpy.props.PointerProperty(type=MeshForgeProperties)


def unregister():
    del bpy.types.Scene.meshforge_props
    for c in reversed(_active_classes()):
        bpy.utils.unregister_class(c)
