"""Phase 1.5 checkpoint inventory (prompt §6: "Hub has every checkpoint"; A4.2: every boundary and final checkpoint
goes to the public checkpoint repo).

    python -m analysis.phase15.hub_check

For every finished Phase 1.5 model-producing run (pretraining branches and merges, RL, SFT): does the checkpoint repo
hold its model (a pretraining run's ckpt.pt or a merge's model.safetensors; an RL/SFT run's
checkpoints/step_*/model.safetensors, with the steps listed)? A run without one is classed by where it ran:
an Azure ML lane (its checkpoints are in the workspace blob store, p15/<lane>/rl/<run>/checkpoints: recoverable),
a Kaggle lane built with drop_checkpoints (A15: small disk, the logged curves are the result), or a Colab runtime
(ended: gone). Writes results/phase15/hub_inventory.json and analysis/phase15/HUB.md.
"""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
PRETRAIN = ([f"n-s{s}-{a}" for s in (3, 4, 5) for a in ("stable", "B", "C", "D", "E05", "E10", "E25", "E50")] +
            [f"s15-{a}" for a in ("stable", "B", "C", "D")])


def blob_models(lane, run):
    """model.safetensors steps of a run in the Azure ML workspace blob store (az CLI, the signed-in account's key)."""
    acc = subprocess.run(["az", "ml", "workspace", "show", "-n", "cooldown-p15-ws", "-g", "rg-cooldown-rl-scus", "--query",
                          "storage_account", "-o", "tsv"], capture_output=True, text=True, timeout=120).stdout.strip()
    con = subprocess.run(["az", "ml", "datastore", "show", "-n", "workspaceblobstore", "-g", "rg-cooldown-rl-scus", "-w",
                          "cooldown-p15-ws", "--query", "container_name", "-o", "tsv"], capture_output=True, text=True,
                         timeout=120).stdout.strip()
    r = subprocess.run(["az", "storage", "blob", "list", "--account-name", acc.split("/")[-1], "--container-name", con,
                        "--auth-mode", "key", "--prefix", f"p15/{lane}/rl/{run}/checkpoints/", "--query",
                        "[?ends_with(name,'model.safetensors')].name", "-o", "json"], capture_output=True, text=True,
                       timeout=300)
    names = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else []
    return sorted({int(m.group(1)) for n in names for m in [re.search(r"step_(\d+)/model", n)] if m})


def finished_runs():
    out = {}
    for d in sorted((ROOT / "results/phase15").glob("*/*")):
        n = d.name
        if not d.is_dir() or not (n.startswith("rl-p15-") or re.match(r"p15-(w2|w2x|w4-sft|w7-s)-n?", n)):
            continue
        if n == "p15-w2-smoke" or not ((d / "segment.json").exists() or (d / "DONE").exists()):
            continue
        rj = d / "run.json"
        out[n] = json.loads(rj.read_text()).get("colab_account") if rj.exists() else None
    return out


def main(argv=None):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(HUB)
    hub = {}
    for f in files:
        m = re.match(r"runs/([^/]+)/(.*)", f)
        if m:
            hub.setdefault(m.group(1), []).append(m.group(2))
    lanes = json.loads((ROOT / "runs/aml15/lanes.json").read_text())
    aml_of = {j: k for k, v in lanes.items() if isinstance(v, dict) for j in v.get("jobs", [])}
    rows = []
    for n in PRETRAIN:
        fs = hub.get(n, [])
        ok = "ckpt.pt" in fs or "model.safetensors" in fs
        seg = "segment.json" in fs or "model.safetensors" in fs
        rows.append({"run": n, "kind": "pretrain", "on_hub": ok, "steps": [], "where": "Hub" if ok else
                     ("training" if seg or n.split("-")[-1].startswith("E") else "missing")})
    for n, acct in finished_runs().items():
        fs = hub.get(n, [])
        steps = sorted({int(m.group(1)) for f in fs for m in [re.match(r"checkpoints/step_(\d+)/model.safetensors", f)] if m})
        kind = "rl" if n.startswith("rl-") else "sft"
        if steps:
            where = "Hub"
        elif n in aml_of and blob_models(aml_of[n], n):
            where = f"Azure ML blob store ({aml_of[n]}): recoverable, steps {blob_models(aml_of[n], n)}"
        elif n in aml_of:
            where = f"Azure ML lane ({aml_of[n]}): no model file synced, not kept"
        elif acct and str(acct).startswith("kaggle:"):
            where = "Kaggle lane, drop_checkpoints (A15): not kept"
        elif acct:
            where = f"Colab ({acct}): runtime ended, not kept"
        else:
            where = "unknown"
        rows.append({"run": n, "kind": kind, "on_hub": bool(steps), "steps": steps, "where": where})
    dest = ROOT / "results/phase15/hub_inventory.json"
    dest.write_text(json.dumps(rows, indent=1) + "\n")
    cls = Counter((r["kind"], r["where"].split(" (")[0].split(":")[0] + (": not kept" if "not kept" in r["where"] else
                                                                              ": recoverable" if "recoverable" in r["where"] else ""))
                  for r in rows)
    L = ["# Phase 1.5 checkpoint inventory", "",
         f"Source: `results/phase15/hub_inventory.json` (`python -m analysis.phase15.hub_check`), against the public "
         f"repo `{HUB}`.", "", "| kind | where the model is | runs |", "| --- | --- | --- |"]
    for (k, w), c in sorted(cls.items()):
        L.append(f"| {k} | {w} | {c} |")
    L += ["", "## Not on the Hub", "", "| run | where |", "| --- | --- |"]
    L += [f"| {r['run']} | {r['where']} |" for r in rows if not r["on_hub"]]
    (ROOT / "analysis/phase15/HUB.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(cls)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
