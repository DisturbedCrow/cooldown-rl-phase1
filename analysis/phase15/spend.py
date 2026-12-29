"""Phase 1.5 spend ledger per wave (prompt §6: "Spend ledger per wave vs the caps").

    python -m analysis.phase15.spend [--refresh]

Two independent numbers:
1. **Attributed GPU time per wave.** Azure VM slots: every "job started" in runs/dispatch15/dispatch.log up to the
   event that ends it ("job finished", "JOB FAILED ...", "slot died ...", or the VM's "worker not running" requeue),
   still-running jobs up to now. The A100's hour is shared by the jobs running on it at that moment (equal split); a T4
   VM runs one job. Azure ML lanes: StartTimeUtc -> EndTimeUtc of each lane's AML job (`az ml job show`; includes any
   preempted spell, so an upper bound), split over the lane's runs by their @@DONE seconds in the lane's log
   (runs/watch/colab_<lane>.txt). Priced with the Azure retail prices API (Spot / Low Priority, Linux), cached in
   results/phase15/spend/prices.json. Kaggle and Colab lanes cost $0 and are not listed.
2. **Billed cost** of the rg-cooldown-rl-* resource groups from Azure Cost Management (ActualCost, INR, by resource
   group and meter subcategory), 2026-12-28 onwards. It includes disks, IPs, idle VM time and storage, lags by up to a
   day, and the first day includes Phase 1's Azure runs (Track S C_S re-run, probes).
Writes results/phase15/spend/ledger.json and analysis/phase15/SPEND.md.
"""
import argparse
from collections import defaultdict
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase15/spend"
LOG = ROOT / "runs/dispatch15/dispatch.log"
RGS = ("rg-cooldown-rl-scus", "rg-cooldown-rl-sea", "rg-cooldown-rl-ci")
AML_RG, AML_WS = "rg-cooldown-rl-scus", "cooldown-p15-ws"
VM_SKU = {"crl-a100-01": ("Standard_NC24ads_A100_v4", "southeastasia"), "crl-t4-01": ("Standard_NC4as_T4_v3", "southcentralus"),
          "crl-t4-02": ("Standard_NC4as_T4_v3", "southcentralus"), "crl-t4-03": ("Standard_NC4as_T4_v3", "centralindia"),
          "crl-t4-04": ("Standard_NC4as_T4_v3", "centralindia")}
AML_SKU = ("Standard_NC4as_T4_v3", "southcentralus")
END_MSGS = ("job finished", "JOB FAILED: queued again", "JOB FAILED FOR GOOD",
            "slot died without a result (VM restarted): queued again")
START_DAY = dt.date(2026, 12, 29)  # the Phase 1.5 queue log starts 2026-12-29 00:36 IST
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def retail(sku, region, kind, currency):
    """Hourly Linux price of a VM size: kind "Spot" or "Low Priority"."""
    flt = f"armSkuName eq '{sku}' and armRegionName eq '{region}' and priceType eq 'Consumption'"
    url = "https://prices.azure.com/api/retail/prices?" + urllib.parse.urlencode({"currencyCode": currency, "$filter": flt})
    with urllib.request.urlopen(url, timeout=60) as r:
        items = json.loads(r.read())["Items"]
    hits = [i for i in items if i["meterName"].endswith(kind) and "Windows" not in i["productName"]]
    if len(hits) != 1:
        raise SystemExit(f"price of {sku} {region} {kind}: {len(hits)} matching meters")
    return {"price": hits[0]["retailPrice"], "meter": hits[0]["meterName"], "product": hits[0]["productName"]}


def prices(refresh):
    f = OUT / "prices.json"
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    keys = {f"{s}|{r}|Spot" for s, r in VM_SKU.values()} | {f"{AML_SKU[0]}|{AML_SKU[1]}|Low Priority"}
    out = {"fetched": time.strftime("%Y-%m-%d %H:%M IST"), "items": {}}
    for k in sorted(keys):
        s, r, kind = k.split("|")
        out["items"][k] = {c: retail(s, r, kind, c) for c in ("USD", "INR")}
    f.write_text(json.dumps(out, indent=1) + "\n")
    return out


def wave_of_jobs():
    waves = {}
    for f in sorted((ROOT / "configs/phase15/jobs").glob("*.json")):
        for j in json.loads(f.read_text()):
            waves[j["name"]] = "w6e (A27)" if "w6e" in f.name else j.get("wave", "?")
    return waves


def wave_from_name(name):
    m = re.match(r"(?:rl-)?p15-([a-z0-9]+)-", name)
    if m:
        return m.group(1)
    if name.startswith(("passk", "measure")) or re.match(r"s\d+:", name):  # W6 pre-RL lanes (A23/A26): models
        return "w6"
    return "?"


def vm_intervals(now):
    """[(job, vm, start, end)] in datetime IST, from the queue log (times are clock times; the day advances when the
    clock goes backwards by more than an hour)."""
    day, last, opened, out = START_DAY, None, {}, []
    for line in LOG.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        h, m, s = map(int, e["t"].split(":"))
        sec = h * 3600 + m * 60 + s
        if last is not None and sec < last - 3600:
            day += dt.timedelta(days=1)
        last = sec
        t = dt.datetime.combine(day, dt.time(h, m, s), IST)
        msg = e.get("msg", "")
        if msg == "job started":
            if e["job"] in opened:  # a start without a logged end: close the old interval here
                vm0, t0 = opened.pop(e["job"])
                out.append((e["job"], vm0, t0, t))
            opened[e["job"]] = (e["vm"], t)
        elif msg in END_MSGS and e.get("job") in opened:
            vm0, t0 = opened.pop(e["job"])
            out.append((e["job"], vm0, t0, t))
        elif msg.startswith("worker not running"):
            for j in e.get("requeued", []):
                if j in opened:
                    vm0, t0 = opened.pop(j)
                    out.append((j, vm0, t0, t))
    for j, (vm0, t0) in opened.items():
        out.append((j, vm0, t0, now))
    return out


def vm_hours(intervals):
    """Per job: (vm, hours of the VM it is charged for). A100: equal split among concurrent jobs (sweep line)."""
    charged = defaultdict(float)
    a100 = [(j, s, e) for j, vm, s, e in intervals if vm == "crl-a100-01"]
    for j, vm, s, e in intervals:
        if vm != "crl-a100-01":
            charged[(j, vm)] += (e - s).total_seconds() / 3600
    points = sorted({t for _, s, e in a100 for t in (s, e)})
    for a, b in zip(points, points[1:]):
        live = [j for j, s, e in a100 if s <= a and e >= b]
        for j in live:
            charged[(j, "crl-a100-01")] += (b - a).total_seconds() / 3600 / len(live)
    return charged


def aml_lanes(refresh):
    f = OUT / "aml_jobs.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    lanes = json.loads((ROOT / "runs/aml15/lanes.json").read_text())
    for lane, v in lanes.items():
        if lane.startswith("_") or not isinstance(v, dict):
            continue
        if cache.get(lane, {}).get("status") in ("Completed", "Failed", "Canceled") and not refresh:
            continue
        r = subprocess.run(["az", "ml", "job", "show", "-n", v["job"], "-g", AML_RG, "-w", AML_WS, "-o", "json"],
                           capture_output=True, text=True, timeout=180)
        if r.returncode:
            continue
        d = json.loads(r.stdout)
        p = d.get("properties", {})
        cache[lane] = {"job": v["job"], "jobs": v.get("jobs", []), "status": d.get("status"),
                       "start": p.get("StartTimeUtc"), "end": p.get("EndTimeUtc")}
    f.write_text(json.dumps(cache, indent=1) + "\n")
    return cache


def lane_split(lane, jobs):
    """Fractions of a lane's time per run, from its @@DONE seconds (equal split when the log has none)."""
    log = ROOT / f"runs/watch/colab_{lane}.txt"
    secs = {}
    if log.exists():
        for m in re.finditer(r"@@DONE (\S+) rc=-?\d+ (\d+)s", log.read_text()):
            secs[m.group(1)] = secs.get(m.group(1), 0) + int(m.group(2))
    if not secs:
        return {j: 1 / len(jobs) for j in jobs} if jobs else {}
    tot = sum(secs.values())
    return {j: s / tot for j, s in secs.items()}


def billed():
    body = {"type": "ActualCost", "timeframe": "Custom",
            "timePeriod": {"from": "2026-12-28T00:00:00Z", "to": time.strftime("%Y-%m-%dT23:59:59Z", time.gmtime())},
            "dataset": {"granularity": "None", "aggregation": {"totalCost": {"name": "Cost", "function": "Sum"}},
                        "grouping": [{"type": "Dimension", "name": "ResourceGroupName"},
                                     {"type": "Dimension", "name": "MeterSubCategory"}]}}
    tmp = OUT / "cost_query.json"
    tmp.write_text(json.dumps(body))
    sub = subprocess.run(["az", "account", "show", "--query", "id", "-o", "tsv"], capture_output=True, text=True,
                         timeout=60).stdout.strip()
    r = subprocess.run(["az", "rest", "--method", "post", "--url",
                        f"https://management.azure.com/subscriptions/{sub}/providers/Microsoft.CostManagement/query"
                        "?api-version=2023-03-01", "--body", f"@{tmp}", "-o", "json"], capture_output=True, text=True,
                       timeout=240)
    tmp.unlink()
    if r.returncode:
        return None
    d = json.loads(r.stdout)["properties"]
    cols = [c["name"] for c in d["columns"]]
    rows = [dict(zip(cols, row)) for row in d["rows"]]
    rows = [x for x in rows if x["ResourceGroupName"].lower() in RGS]
    return {"queried": time.strftime("%Y-%m-%d %H:%M IST"), "currency": sorted({x["Currency"] for x in rows}),
            "rows": rows, "total": sum(x["Cost"] for x in rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refresh", action="store_true", help="fetch prices and every AML lane again")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(IST).replace(microsecond=0)
    pr = prices(a.refresh)["items"]
    waves = wave_of_jobs()
    per = defaultdict(lambda: {"a100_h": 0.0, "t4_vm_h": 0.0, "t4_aml_h": 0.0, "usd": 0.0, "inr": 0.0})
    for (job, vm), h in vm_hours(vm_intervals(now)).items():
        sku, region = VM_SKU[vm]
        p = pr[f"{sku}|{region}|Spot"]
        w = per[waves.get(job, wave_from_name(job))]
        w["a100_h" if vm == "crl-a100-01" else "t4_vm_h"] += h
        w["usd"] += h * p["USD"]["price"]
        w["inr"] += h * p["INR"]["price"]
    lp = pr[f"{AML_SKU[0]}|{AML_SKU[1]}|Low Priority"]
    lanes = aml_lanes(a.refresh)
    for lane, v in lanes.items():
        if not v.get("start"):
            continue
        s = dt.datetime.fromisoformat(v["start"]).replace(tzinfo=dt.timezone.utc)
        e = dt.datetime.fromisoformat(v["end"]).replace(tzinfo=dt.timezone.utc) if v.get("end") else now
        h = (e - s).total_seconds() / 3600
        for job, frac in lane_split(lane, v["jobs"]).items():
            w = per[waves.get(job, wave_from_name(job))]
            w["t4_aml_h"] += h * frac
            w["usd"] += h * frac * lp["USD"]["price"]
            w["inr"] += h * frac * lp["INR"]["price"]
    bill = billed()
    ledger = {"computed": now.strftime("%Y-%m-%d %H:%M IST"), "per_wave": dict(sorted(per.items())),
              "total_attributed_usd": sum(w["usd"] for w in per.values()),
              "total_attributed_inr": sum(w["inr"] for w in per.values()), "billed": bill,
              "prices": pr, "cap": "prompt: Azure <= $80 without asking; lifted by A6 (the human: cost is no issue)"}
    (OUT / "ledger.json").write_text(json.dumps(ledger, indent=1) + "\n")
    inr_per_usd = lp["INR"]["price"] / lp["USD"]["price"]
    L = ["# Phase 1.5 spend ledger", "",
         f"Computed {ledger['computed']} by `python -m analysis.phase15.spend` (`results/phase15/spend/ledger.json`). "
         "GPU time attributed to each wave from the queue log (Azure VMs; the A100's hour split among the jobs "
         "sharing it) and from Azure ML lane run times (upper bound: includes preempted spells), priced at Azure "
         "retail Spot / Low Priority rates (prices API, cached in `prices.json`). Kaggle and Colab lanes: $0.", "",
         "| wave | A100 h | T4 VM h | T4 Azure ML h | ≈ USD |", "| --- | --- | --- | --- | --- |"]
    for k, w in ledger["per_wave"].items():
        L.append(f"| {k} | {w['a100_h']:.1f} | {w['t4_vm_h']:.1f} | {w['t4_aml_h']:.1f} | {w['usd']:.2f} |")
    L.append(f"| **total** | {sum(w['a100_h'] for w in per.values()):.1f} | {sum(w['t4_vm_h'] for w in per.values()):.1f} | "
             f"{sum(w['t4_aml_h'] for w in per.values()):.1f} | **{ledger['total_attributed_usd']:.2f}** |")
    rates = ", ".join(f"{k.split('|')[0].replace('Standard_', '')} {k.split('|')[1]} {k.split('|')[2]} "
                      f"${v['USD']['price']:.4f}/h" for k, v in pr.items())
    L += ["", f"Rates: {rates}."]
    if bill:
        by_rg = defaultdict(float)
        for x in bill["rows"]:
            by_rg[x["ResourceGroupName"]] += x["Cost"]
        L += ["", f"## Billed (Azure Cost Management, ActualCost, queried {bill['queried']})", "",
              "| resource group | billed (INR) | ≈ USD |", "| --- | --- | --- |"]
        for rg, c in sorted(by_rg.items()):
            L.append(f"| {rg} | {c:.0f} | {c / inr_per_usd:.2f} |")
        L.append(f"| **total since 2026-12-28** | **{bill['total']:.0f}** | **{bill['total'] / inr_per_usd:.2f}** |")
        L += ["", f"USD from INR at the retail API's own ratio ({inr_per_usd:.2f} INR per USD). Billed includes disks, IPs, "
              "idle VM time, Azure ML storage and load balancer, lags by up to a day, and its first day includes "
              "Phase 1's Azure runs; so billed − attributed is not all Phase 1.5 overhead."]
    L += ["", f"Cap: {ledger['cap']}."]
    (ROOT / "analysis/phase15/SPEND.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
