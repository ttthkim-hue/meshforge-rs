import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
mcp_py = root / "mcp_server" / "meshforge_mcp.py"
suz_glb = root / "benchmarks" / "v060_textured_ai_glb" / "suzanne_textured_ai_63k.glb"
out_dir = root / "benchmarks" / "mcp_e2e_out"
out_dir.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
proc = subprocess.Popen(
    [sys.executable, str(mcp_py)],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

def rpc(req: dict) -> dict:
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"No response for {req}"
    return json.loads(line)

r_init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
assert r_init["result"]["serverInfo"]["name"] == "meshforge-mcp"
startup_ms = (time.perf_counter() - t0) * 1000.0

r_list = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
tools = r_list["result"]["tools"]
assert len(tools) == 4, f"Expected 4 tools, got {len(tools)}"
schema_chars = len(json.dumps(tools))

r_health = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "meshforge_health", "arguments": {}}})
health = json.loads(r_health["result"]["content"][0]["text"])
assert health["ok"] and health["cli_found"]

r_analyze = rpc({
    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
    "params": {"name": "meshforge_analyze", "arguments": {"input_path": str(suz_glb)}}
})
analyze = json.loads(r_analyze["result"]["content"][0]["text"])
assert analyze["ok"] and analyze["estimated_tris"] == 62976

r_opt = rpc({
    "jsonrpc": "2.0", "id": 5, "method": "tools/call",
    "params": {
        "name": "meshforge_optimize",
        "arguments": {"input_path": str(suz_glb), "out_dir": str(out_dir), "preset": "unity", "tex_size": 2048}
    }
})
opt = json.loads(r_opt["result"]["content"][0]["text"])
assert opt["ok"] and opt["version"] == "1.1.0" and opt["non_manifold_edges"] == 0
assert opt["lod1_baked_res"] == 1024 and opt["lod2_baked_res"] == 512

proc.stdin.close()
proc.wait(timeout=5)

report = {
    "ok": True,
    "mcp_startup_ms": round(startup_ms, 2),
    "tool_count": len(tools),
    "schema_chars": schema_chars,
    "approx_schema_tokens": schema_chars // 4,
    "cli_size_mb": health["cli_size_mb"],
    "analyze_tris": analyze["estimated_tris"],
    "optimize_total_ms": opt["total_ms"],
    "optimize_rms_pct": opt["surface_rms_err_pct"],
    "optimize_quad_pct": opt["quad_ratio_pct"],
}
(root / "benchmarks" / "mcp_e2e_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("MCP_E2E_OK", json.dumps(report))
