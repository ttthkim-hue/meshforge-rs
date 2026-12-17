#!/usr/bin/env python3
"""
MeshForge-RS Ultra-Lightweight MCP Server (v1.1.0)
Zero third-party dependencies (pure Python stdlib JSON-RPC 2.0 over stdio).
4-Tool minimal schema (~750 tokens) for Claude Code, Cursor, Windsurf, and AI 3D agents.
Wraps the pure-Rust `meshforge_cli` binary without requiring Blender GUI.
"""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

SERVER_NAME = "meshforge-mcp"
SERVER_VERSION = "1.1.0"
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "meshforge_analyze",
        "description": "Fast headless inspection of a 3D GLB/OBJ mesh (file size, glTF header, mesh/texture stats, and recommended MeshForge preset).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to .glb or .obj file"}
            },
            "required": ["input_path"]
        }
    },
    {
        "name": "meshforge_optimize",
        "description": "1-shot True QEM retopology, 3-tier LODs (LOD0/1/2), UV pack, and 2K/4K 4-map PBR re-bake (Albedo/Normal/ORM/AO) via pure-Rust engine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to input .glb or .obj"},
                "out_dir": {"type": "string", "description": "Output directory for clean GLB, LODs, quad OBJ, and PBR maps"},
                "preset": {"type": "string", "enum": ["ue5", "unity", "blender_subd", "custom"], "default": "unity"},
                "target_tris": {"type": "integer", "description": "Target LOD0 triangles (used when preset=custom)", "default": 5000},
                "tex_size": {"type": "integer", "enum": [512, 1024, 2048, 4096], "default": 2048}
            },
            "required": ["input_path", "out_dir"]
        }
    },
    {
        "name": "meshforge_batch",
        "description": "Batch-optimize an entire directory of .glb/.obj AI meshes into game-ready LODs + PBR assets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "batch_dir": {"type": "string", "description": "Folder containing .glb/.obj files"},
                "out_dir": {"type": "string", "description": "Output root folder"},
                "preset": {"type": "string", "enum": ["ue5", "unity", "blender_subd"], "default": "unity"}
            },
            "required": ["batch_dir", "out_dir"]
        }
    },
    {
        "name": "meshforge_health",
        "description": "Verify MeshForge-RS native Rust engine binary availability, version, and CPU thread capacity.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    }
]


def find_cli_binary() -> Path:
    env_p = os.environ.get("MESHFORGE_CLI_PATH", "").strip()
    if env_p and Path(env_p).exists():
        return Path(env_p)
    here = Path(__file__).resolve().parent.parent
    for cand in [
        here / "engine_rs" / "target" / "release" / "meshforge_cli.exe",
        here / "engine_rs" / "target" / "release" / "meshforge_cli",
        here / "bin" / "meshforge_cli.exe",
        here / "bin" / "meshforge_cli",
    ]:
        if cand.exists():
            return cand
    raise FileNotFoundError("meshforge_cli binary not found; set MESHFORGE_CLI_PATH")


def analyze_mesh(input_path: str) -> dict:
    p = Path(input_path)
    if not p.exists():
        return {"ok": False, "error": f"File not found: {input_path}"}
    ext = p.suffix.lower()
    size_bytes = p.stat().st_size
    info = {
        "ok": True,
        "path": str(p),
        "format": ext.lstrip("."),
        "size_mb": round(size_bytes / (1024 * 1024), 3),
    }
    if ext == ".glb" and size_bytes >= 20:
        with p.open("rb") as f:
            hdr = f.read(20)
            magic, version, total_len, chunk_len, chunk_type = struct.unpack("<4sIIII", hdr)
            if magic == b"glTF" and chunk_type == 0x4E4F534A:
                j = json.loads(f.read(chunk_len).decode("utf-8", errors="ignore"))
                info["gltf_version"] = version
                info["meshes"] = len(j.get("meshes", []))
                info["materials"] = len(j.get("materials", []))
                info["textures"] = len(j.get("textures", []))
                info["images"] = len(j.get("images", []))
                total_indices = 0
                for m in j.get("meshes", []):
                    for prim in m.get("primitives", []):
                        idx_acc = prim.get("indices")
                        if idx_acc is not None and idx_acc < len(j.get("accessors", [])):
                            total_indices += j["accessors"][idx_acc].get("count", 0)
                est_tris = total_indices // 3
                info["estimated_tris"] = est_tris
                info["recommended_preset"] = "ue5" if est_tris >= 80000 else "unity"
    elif ext == ".obj":
        v_cnt = f_cnt = 0
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    v_cnt += 1
                elif line.startswith("f "):
                    f_cnt += 1
        info["verts"] = v_cnt
        info["faces"] = f_cnt
        info["recommended_preset"] = "ue5" if f_cnt >= 80000 else "unity"
    return info


def run_cli(args: list[str], timeout_s: int = 120) -> dict:
    cli = find_cli_binary()
    r = subprocess.run([str(cli)] + args, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        return {"ok": False, "returncode": r.returncode, "stderr": r.stderr[-500:]}
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "error": "Empty stdout from meshforge_cli"}
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return {"ok": True, "raw_output": lines[-1]}


def handle_tool_call(name: str, arguments: dict) -> dict:
    if name == "meshforge_health":
        try:
            cli = find_cli_binary()
            return {
                "ok": True,
                "server": SERVER_NAME,
                "version": SERVER_VERSION,
                "cli_found": True,
                "cli_size_mb": round(cli.stat().st_size / (1024 * 1024), 3),
                "cpu_threads": os.cpu_count() or 4,
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}

    if name == "meshforge_analyze":
        return analyze_mesh(arguments["input_path"])

    if name == "meshforge_optimize":
        inp = Path(arguments["input_path"])
        if not inp.exists():
            return {"ok": False, "error": f"Input not found: {inp}"}
        out_dir = Path(arguments["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        flag = "--input-glb" if inp.suffix.lower() == ".glb" else "--input"
        cmd = [flag, str(inp), "--out-dir", str(out_dir)]
        preset = arguments.get("preset", "unity")
        if preset in ("ue5", "unity", "blender_subd"):
            cmd += ["--preset", preset]
        if "target_tris" in arguments and preset == "custom":
            cmd += ["--target-tris", str(int(arguments["target_tris"]))]
        if "tex_size" in arguments:
            cmd += ["--tex-size", str(int(arguments["tex_size"]))]
        res = run_cli(cmd)
        if res.get("ok"):
            res["outputs"] = [
                str(out_dir / "clean_game_ready.glb"),
                str(out_dir / "clean_lod1.glb"),
                str(out_dir / "clean_lod2.glb"),
                str(out_dir / "clean_quad_retopo.obj"),
            ]
        return res

    if name == "meshforge_batch":
        bdir = Path(arguments["batch_dir"])
        if not bdir.is_dir():
            return {"ok": False, "error": f"Batch dir not found: {bdir}"}
        out_dir = Path(arguments["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        preset = arguments.get("preset", "unity")
        return run_cli(["--batch-dir", str(bdir), "--out-dir", str(out_dir), "--preset", preset], timeout_s=300)

    return {"ok": False, "error": f"Unknown tool: {name}"}


def send_response(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            continue
        elif method == "initialize":
            send_response({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            })
        elif method == "tools/list":
            send_response({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS},
            })
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                payload = handle_tool_call(tname, targs)
                is_err = not bool(payload.get("ok", True))
            except Exception as e:
                payload = {"ok": False, "error": str(e)}
                is_err = True
            send_response({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "isError": is_err,
                },
            })
        elif req_id is not None:
            send_response({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
