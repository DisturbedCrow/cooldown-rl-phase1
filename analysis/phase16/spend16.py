"""Phase 1.6 spend ledger (R9), an upper bound from logged times x retail Spot rates (PREREG money table).

    python -m analysis.phase16.spend16      -> analysis/phase16/SPEND16.md, results/phase16/spend/spend.json

VMs: each interval from a "starting it" (or the first Phase 1.6 start) line of runs/dispatch16/dispatch.log to the next
"deallocated" line, or to now while running (Azure bills Spot VMs per minute while allocated). Azure ML lanes: from each
lane's creation to its end (or now), queue time included (an upper bound). Rates: T4 VM $0.179/h, A100 80 GB $0.970/h
(retail Spot, 2026-12-29), Azure ML low-priority T4 node billed at the T4 VM rate (upper bound). Disks and storage not
included.
"""
import datetime as dt
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RATE = {"T4": 0.179, "A100": 0.970}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def parse_log():
    rows = [json.loads(x) for x in (ROOT / "runs/dispatch16/dispatch.log").read_text().splitlines() if x.strip()]
    return rows


def main():
    workers = json.loads((ROOT / "runs/dispatch16/workers.json").read_text())
    rows = parse_log()
    today = dt.date(2026, 12, 31)
    now = dt.datetime.now(IST)
    intervals = {vm: [] for vm in workers}
    open_ = {}
    day = today
    last_t = None
    for r in rows:
        t = dt.datetime.strptime(r["t"], "%H:%M:%S").time()
        if last_t and t < last_t:
            day += dt.timedelta(days=1)
        last_t = t
        when = dt.datetime.combine(day, t, IST)
        vm = r.get("vm")
        if vm not in workers:
            continue
        if "starting it" in r["msg"] and vm not in open_:
            open_[vm] = when
        if "job started" in r["msg"] and vm not in open_:
            open_[vm] = when
        if "deallocated" in r["msg"] and vm in open_:
            intervals[vm].append((open_.pop(vm), when))
    for vm, t0 in open_.items():
        intervals[vm].append((t0, now))
    vms = {}
    for vm, ivs in intervals.items():
        h = sum((b - a).total_seconds() for a, b in ivs) / 3600
        vms[vm] = {"hours": h, "gpu": workers[vm]["gpu"], "usd": h * RATE[workers[vm]["gpu"]]}
    aml = {}
    lanes = json.loads((ROOT / "runs/aml16/lanes.json").read_text()) if (ROOT / "runs/aml16/lanes.json").exists() else {}
    # Phase 1.6's RL lanes on the Phase 1.5 lane runner (P3.3 D: p16d*, P3.2 X1: p16x*; A39) are in runs/aml15/lanes.json
    f15 = ROOT / "runs/aml15/lanes.json"
    lanes.update({k: v for k, v in (json.loads(f15.read_text()) if f15.exists() else {}).items() if k.startswith("p16")})
    for lane, st in lanes.items():
        out = subprocess.run(["az", "ml", "job", "show", "-n", st["job"], "-g", "rg-cooldown-rl-scus", "-w", "cooldown-p15-ws",
                              "--query", "{c:creation_context.created_at,e:properties.EndTimeUtc,s:status}", "-o", "json"],
                             capture_output=True, text=True, timeout=120).stdout
        try:
            d = json.loads(out)
        except json.JSONDecodeError:
            continue
        def tz(x):
            x = dt.datetime.fromisoformat(x.replace("Z", "+00:00"))
            return x if x.tzinfo else x.replace(tzinfo=dt.timezone.utc)
        start = tz(d["c"])
        end = tz(d["e"]) if d.get("e") else now
        h = max(0.0, (end - start).total_seconds() / 3600)
        aml[lane] = {"hours": h, "status": d["s"], "usd": h * RATE["T4"]}
    total = sum(v["usd"] for v in vms.values()) + sum(v["usd"] for v in aml.values())
    res = {"computed": now.strftime("%Y-%m-%d %H:%M IST"), "vms": vms, "aml": aml, "total_usd": total, "cap_usd": 60}
    (ROOT / "results/phase16/spend").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/phase16/spend/spend.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["# Phase 1.6 spend (upper bound; R9)", "", f"Computed {res['computed']} by `analysis/phase16/spend16.py`.", "",
         "| resource | GPU | hours | USD |", "| --- | --- | --- | --- |"]
    for vm, v in vms.items():
        L.append(f"| {vm} | {v['gpu']} | {v['hours']:.2f} | {v['usd']:.2f} |")
    for lane, v in aml.items():
        L.append(f"| Azure ML {lane} ({v['status']}) | T4 low priority | {v['hours']:.2f} | {v['usd']:.2f} |")
    L += [f"| **total** | | | **{total:.2f}** of the $60 cap |"]
    (ROOT / "analysis/phase16/SPEND16.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"total_usd": round(total, 2)}))


if __name__ == "__main__":
    main()
