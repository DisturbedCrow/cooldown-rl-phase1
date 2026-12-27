# Azure GPU options — sponsored subscription probe

Status: **Path A works.** Spot quota raised by portal support request (auto-approved in minutes); a spot **T4** (South Central US) and a spot **A100 80 GB** (Southeast Asia) were deployed and benchmarked, then deleted.
Probe dates: 2026-12-26 → 2026-12-27 (UTC). Probe spend: **≈ $0.35** (see §8). All `rg-cooldown-probe-*` groups deleted.
Raw data: `runs/azure/inv/`, every `az` call logged in `runs/azure/log/` (gitignored). Scripts: `scripts/azure_probe/`. Benchmarks: `results/stage0/azure-bench-*.json`.

## 0. Headline

| GPU (spot) | Region | $/h | nano_50m best (tok/s) | Track N 7.6B tok | smollm2_135m best (tok/s) | Track S 1.0B tok |
|---|---|---|---|---|---|---|
| T4 16 GB `NC4as_T4_v3` | southcentralus | 0.179 | 27,620 (mb16, compile) | 76.4 h ≈ **$13.7** | 12,761 (mb8, compile) | 21.8 h ≈ $3.9 |
| A100 80 GB `NC24ads_A100_v4` | southeastasia | 0.970 | 194,988 (mb64, compile) | 10.8 h ≈ **$10.5** | 83,632 (mb32, compile) | 3.3 h ≈ $3.2 |

The A100 is 7× faster than the T4 and *cheaper per token*. Both measured with `--steps 6 --timed_from 3` (short; indicative, ±10%). No eviction during either run. Deploy time 72 s (T4), 69 s (A100). Benchmark code `df68e5a`, torch 2.14.1+cu130 on `microsoft-dsvm:ubuntu-hpc:2204`.

Not available on Azure at all: **RTX 4090** (consumer GeForce; no Azure SKU). **H100 (`NC40ads_H100_v5`) and A10 (`NV36ads_A10_v5`) are `NotAvailableForSubscription`** in every region checked (A10 is open only in centralus).

## 1. Subscription

| Field | Value |
|---|---|
| Subscription | `faf17491-b87f-4c1c-af03-dd595b71114e` ("Azure subscription 1"), the only one on the account |
| Offer (`quotaId`) | `Sponsored_2016-01-01`, spending limit Off |
| Credit balance / expiry | **Could not read** — `Microsoft.Consumption/balances` and `credits/balanceSummary` return `Not Found` on this offer. Check the sponsorship / Founders Hub portal. |
| Providers | MachineLearningServices and Batch registered during the probe (free); App, Compute already registered |
| Existing resources | 2 CPU VMs in centralindia (`gemini-cli-dev-1` D8as_v5, `memcode-build-1` D32ads_v5), both deallocated — not GPU, untouched |

## 2. Quota picture at the start of the probe (all 15 regions checked)

> After the support requests (§7): Spot vCPUs = **8** in southcentralus / centralindia, **24** in southeastasia; AML low-priority = **24** in southcentralus.

Regions: southcentralus eastus eastus2 westus2 westus3 northcentralus centralus westeurope northeurope uksouth swedencentral southeastasia centralindia japaneast australiaeast.

| Path | Quota row | Limit (every region) | Needed for 1× T4 |
|---|---|---|---|
| A. Spot VM | Total Regional Low-priority vCPUs | **3** | 4 (NC4as_T4_v3) |
| A. Standard VM | Standard NCASv3_T4 / NVADSA10v5 / NCADS_A100_v4 / NCadsH100v5 Family vCPUs | **0** | 4 |
| A. Standard VM | Total Regional vCPUs | 65 (40 used in centralindia by the deallocated CPU VMs) | — |
| B. Azure ML | Total Cluster Low Priority Regional vCPUs | **0** | 4 |
| B. Azure ML | Standard NCASv3_T4 Family Cluster Dedicated vCPUs (and A10/A100/H100) | **0** | 4 |
| B. Azure ML | Total Cluster Dedicated Regional vCPUs | 350 | — |
| C. Container Apps (westus3, swedencentral, australiaeast) | Subscription Dedicated NCA 100 Gpus | **0**; no T4 consumption quota row exists | 1 |

Notes:
- Per-family AML low-priority rows show `-1` (no per-family cap), so AML low-priority is governed only by the regional total — which is 0 on this offer.
- The spot quota (`lowPriorityCores`) is reported `isQuotaApplicable = True` (adjustable via the Quota API) in eastus, southcentralus, westus2.

## 3. SKU availability (location restrictions for this subscription, Compute SKUs API)

| Region | NC4as/NC8as T4 | NC24ads A100 v4 | NV36ads A10 v5 | NC40ads H100 v5 |
|---|---|---|---|---|
| southcentralus | ok | **blocked** | blocked | blocked |
| eastus | ok | blocked | blocked | blocked |
| eastus2 | — | ok | blocked | blocked |
| westus2 | — | blocked | blocked | blocked |
| westus3 | — | ok | blocked | blocked |
| centralus | — | ok | ok | blocked |
| southeastasia | ok | **ok** | blocked | blocked |
| centralindia | ok | blocked | blocked | blocked |
| swedencentral / westeurope / japaneast | — | ok | blocked | blocked |
| uksouth / australiaeast | — | blocked | blocked | blocked |

"blocked" = `NotAvailableForSubscription`. Raw: `runs/azure/inv/skus-<region>.json`.

## 4. Retail prices (USD/h, Linux, public price API)

| SKU | GPU | southcentralus od / spot | eastus od / spot | southeastasia od / spot | centralindia od / spot |
|---|---|---|---|---|---|
| NC4as_T4_v3 | 1× T4 16 GB | 0.631 / 0.179 | 0.526 / 0.180 | 0.736 / 0.209 | 0.579 / 0.164 |
| NC8as_T4_v3 | 1× T4 16 GB | 0.902 / 0.256 | 0.752 / 0.258 | 1.052 / 0.298 | 0.827 / 0.235 |
| NV36ads_A10_v5 | 1× A10 24 GB | 3.84 / 0.710 | 3.20 / 0.591 | 4.16 / 0.769 | 4.48 / 0.828 |
| NC24ads_A100_v4 | 1× A100 80 GB | 4.408 / 0.815 | 3.673 / 0.679 | 4.775 / 0.970 | 5.142 / 0.950 |
| NC40ads_H100_v5 | 1× H100 94 GB | 8.38 / 1.734 | 6.98 / 1.560 | 9.074 / 1.677 | 9.772 / 4.914 |

Planning estimate at the Kaggle T4 rate (not yet measured on Azure): Track N 7.6B tok ÷ 16,085 tok/s ≈ 131 T4-h ≈ **$23 spot / $83 on-demand** (southcentralus); Track S 1.0B ÷ 7,332 tok/s ≈ 38 T4-h ≈ $7 spot.

## 5. What was attempted

| When (UTC) | Action | Result |
|---|---|---|
| 18:39 | `az quota update lowPriorityCores 3→8`, southcentralus | CLI hung 15 min; no request recorded by Azure |
| 19:1x | Same via Quota REST PUT, southcentralus / southeastasia / centralindia | `RequestThrottled: retry after 3600 seconds` |
| 19:18, 20:21, 21:41 | Single retry each | `RequestThrottled` every time — throttle persists beyond its stated hour |
| 12-27 10:42 | Quota REST PUT, all three regions, 13 h after the last try | `RequestThrottled` |
| 12-27 10:43 | Legacy `Microsoft.Capacity` serviceLimits PUT, southcentralus | `RequestThrottled` — both quota APIs blocked for this subscription |
| 12-27 | **Portal support request filed: SR 2612270030000567** — Compute-VM (cores-vCPUs), Spot vCPUs 3 → 8 (min 4) in Southeast Asia, Central India, South Central US; severity C, email contact | **Approved** within minutes (ticket Closed): Spot = 8 in all three regions |
| 12-27 17:2x | AML Studio quota (needs a workspace: created `cooldownprobe-ws` in `rg-cooldown-probe-southcentralus`): low-priority 0 → 24, southcentralus | **Approved** (2612270030000572 Closed): AML low-priority = 24 |
| 12-27 17:2x | AML Studio quota: NCASv3_T4 Family Cluster Dedicated 0 → 8, southcentralus | Open (2612270030000575) |
| 12-27 17:29 | Support request, Container Apps: Managed Environment Consumption T4 Gpus → 2, westus3 | Open (2612270030000577) |
| 12-27 17:30 | **Spot `NC4as_T4_v3`, southcentralus** | **Succeeded**, 72 s; benchmark 17:32–17:47; deleted 17:48 |
| 12-27 17:5x | Support request (A100): Spot vCPUs → 24 (min 24) in southeastasia, eastus2 | southeastasia **approved** (24) within a minute; eastus2 still 3 (2612270030000589 Open) |
| 12-27 17:5x | Support request (H100): Spot vCPUs → 40 (min 40) in eastus, alt SKU NCads H100 v5 | Open (2612270030000592); H100 is also SKU-blocked, so quota alone will not make it deployable |
| 12-27 18:00 | **Spot `NC24ads_A100_v4`, southeastasia** | **Succeeded**, 69 s; benchmark 18:01–18:13; RG deleted 18:16 |

Earlier (2026-11-18, before this probe) the Quota API recorded failed requests `STANDARDNCADSA100V4FAMILY` 24 (southcentralus, centralindia) and `STANDARDNVADSA10V5FAMILY` 36 (centralindia), error `ContactSupport`.

## 6. Verdict

| Path | Quota now | Deployment | GPU obtained | Spend |
|---|---|---|---|---|
| A. Spot VM | 8 (scus, cin), 24 (sea) | T4 scus **Succeeded**; A100 sea **Succeeded** | **yes — T4 and A100** | ≈ $0.31 |
| B. AML low-priority | 24 low-pri (scus) | not run (time box); A100 is SKU-blocked in scus for VMs, untested for AML | not tested | ≈ $0.02 (workspace) |
| C. Container Apps GPU | 0 (request open) | not attempted | no | $0 |

Claims tested:
1. *"Per-family 0 does not apply to Spot"* — **true.** Standard NCASv3_T4 and NCADS_A100_v4 family quotas are still 0, yet spot T4 and spot A100 deployed. Spot is governed only by the regional low-priority total.
2. *"AML low-priority is a separate quota"* — true; it was 0 and was raised to 24 by an auto-approved request through AML Studio.
3. The capacity-desk refusal (SR 2611180030004963) covered standard family quota only; the **spot quota desk auto-approves** small requests.

Recommendation: run Track N / Track S pretraining on **spot A100 in southeastasia** (≈ $10.5 + $3.2 of credits at the measured rate, checkpointed for eviction). Spot quota 24 = one A100 at a time; ask for more spot vCPUs in southeastasia (and eastus2/westus3 as fallbacks) to run several.

## 7. Requests (all filed 2026-12-27 with the human's approval)

| Ticket | What | Status at 18:16 UTC |
|---|---|---|
| 2612270030000567 | Spot vCPUs 3 → 8: southeastasia, centralindia, southcentralus | Closed — approved |
| 2612270030000572 | AML low-priority 0 → 24, southcentralus | Closed — approved |
| 2612270030000575 | AML NCASv3_T4 dedicated 0 → 8, southcentralus | Open |
| 2612270030000577 | Container Apps T4 GPUs → 2, westus3 | Open |
| 2612270030000589 | Spot vCPUs → 24: southeastasia (approved), eastus2 (pending) — for A100 | Open |
| 2612270030000592 | Spot vCPUs → 40, eastus, alt SKU NCads H100 v5 — for H100 | Open |

Original drafts, kept for reference:

**Spot quota — FILED as SR 2612270030000567 (12-27):** Subscription faf17491-…, Compute-VM (cores-vCPUs), region South Central US, quota "Total Regional Low-priority vCPUs" 3 → 8. Justification: Research pretraining pilot on checkpointed, preemptible jobs; Spot VMs only, so no dedicated GPU capacity is requested.

**Azure ML (Service type: Machine Learning, problem type Quota):** South Central US — Total Cluster Low Priority Regional vCPUs 0 → 24; Standard NCASv3_T4 Family Cluster Dedicated vCPUs 0 → 8; Standard NCADSA100v4 Family Cluster Dedicated vCPUs 0 → 24. Same justification, low-priority preferred.

**Container Apps:** Quota Management System → Azure Container Apps → West US 3 — "Managed Environment Consumption T4 Gpus" 0 → 2; "Subscription NCA 100 GPUs" 0 → 1. Justification as above.

**Note to YC's Microsoft partnership contact:** "Our Microsoft for Startups sponsored subscription (faf17491-…) has GPU quotas of 0 (and Spot capped at 3 vCPUs), and capacity support declined GPU allocations for this offer type (SR 2611180030004963). Could the startup programme grant an exception — ideally Spot/low-priority T4 or A100 quota in South Central US — so we can use our credits for checkpointed pretraining runs?"

## 8. Resources created and cost

| Resource | Where | Up (UTC) | Approx. cost |
|---|---|---|---|
| Spot VM `probe-nc4t4` (NC4as_T4_v3) + disk/NIC/IP/VNet/NSG | rg-cooldown-probe-southcentralus | 17:30–17:48 | 0.3 h × $0.179 ≈ $0.05 |
| AML workspace `cooldownprobe-ws` + storage, key vault, app insights, log analytics | rg-cooldown-probe-southcentralus | 17:2x–18:2x | < $0.05 |
| Spot VM `probe-a100` (NC24ads_A100_v4) + network/disk | rg-cooldown-probe-southeastasia | 18:00–18:16 | 0.27 h × $0.970 ≈ $0.26 |
| **Total** | | | **≈ $0.35** (cap $10) |

Cleanup verified 18:2x UTC: `az group list` shows no `rg-cooldown-probe-*`; `az vm list -d` shows no probe VMs. SSH key `~/.ssh/cooldown_probe` (probe-only) left on the local machine.

Not created by this probe and left untouched: spot T4 VMs `crl-t4-01..04` (rg-cooldown-rl-scus, rg-cooldown-rl-ci), created 18:02–18:05 UTC by another session, running. They use the new spot quota (8 vCPU per region = 2 × NC4as_T4_v3 each in scus and cin).

## 9. Phase 2 estimate and risks

**Phase 2, one spot A100 80 GB (southeastasia), rough.** Throughput extrapolated as ∝ 1/params from the measured 135M rate (83.6k tok/s), and tokens at 20 × params. Planning numbers only.

| Model | tok/s (est.) | Tokens | A100-h | Spot $0.97/h | On-demand $4.78/h |
|---|---|---|---|---|---|
| 360M | ≈ 31k | 7.2B | ≈ 65 | ≈ $63 | ≈ $310 |
| 1.7B | ≈ 6.6k | 34B | ≈ 1,430 | ≈ $1,390 | ≈ $6,800 |

The $10k of credits cover all of Phase 2 at spot rates. The 1.7B run needs either more spot quota (several A100s at once) or about two months of wall-clock on one GPU. Credit expiry **could not be read** because the Consumption API returns Not Found on this offer. Check the Sponsorship / Founders Hub portal.

**Risks.**
- No evictions were seen, but the runs were only 16–18 min each, which says nothing about multi-hour eviction rates.
- No `AllocationFailed` was seen in either region.
- The sponsored offer blocks H100 and A10 at the SKU level, and blocks A100 in South Central US, Central India, West US 2, UK South and Australia East. Capacity support has said it won't approve standard GPU family quota for this offer (SR 2611180030004963). Only the spot desk has approved anything.
- If Azure pulls capacity or evicts mid-run: the training chain checkpoints and is portable, so it can resume on Runpod or another spot region.
- Use one hardware class per track: all-A100 for Track N, so throughput and numerics stay comparable within the track.
