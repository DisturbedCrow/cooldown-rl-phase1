# Azure GPU options — sponsored subscription probe

Status: **inventory complete (§2); no live test yet — every GPU path is blocked by a quota of 0–3 vCPUs.**
Probe date: 2026-12-26 (UTC). Probe spend: **$0** (no resources created).
Raw data: `runs/azure/inv/`, every `az` call logged in `runs/azure/log/` (gitignored). Scripts: `scripts/azure_probe/`.

## 1. Subscription

| Field | Value |
|---|---|
| Subscription | `faf17491-b87f-4c1c-af03-dd595b71114e` ("Azure subscription 1"), the only one on the account |
| Offer (`quotaId`) | `Sponsored_2016-01-01`, spending limit Off |
| Credit balance / expiry | **Could not read** — `Microsoft.Consumption/balances` and `credits/balanceSummary` return `Not Found` on this offer. Check the sponsorship / Founders Hub portal. |
| Providers | MachineLearningServices and Batch registered during the probe (free); App, Compute already registered |
| Existing resources | 2 CPU VMs in centralindia (`gemini-cli-dev-1` D8as_v5, `memcode-build-1` D32ads_v5), both deallocated — not GPU, untouched |

## 2. Quota picture (all 15 regions checked)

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

## 3. SKU availability (restrictions for this subscription)

| SKU | southcentralus | southeastasia | centralindia |
|---|---|---|---|
| Standard_NC4as_T4_v3 | available, zones 1/2/3 | available, zones 1/2/3 | available, zones 1/2/3 |

Other regions/SKUs not enumerated: the full `az vm list-skus` catalogue call hung repeatedly (>10 min) and was abandoned.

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

Earlier (2026-11-18, before this probe) the Quota API recorded failed requests `STANDARDNCADSA100V4FAMILY` 24 (southcentralus, centralindia) and `STANDARDNVADSA10V5FAMILY` 36 (centralindia), error `ContactSupport`.

## 6. Verdict so far

| Path | Quota found | Deployment | GPU obtained | Spend |
|---|---|---|---|---|
| A. Spot VM | 3 vCPU spot (needs 4) | not attempted (below SKU size) | no | $0 |
| B. AML low-priority | 0 | not attempted | no | $0 |
| C. Container Apps GPU | 0 / none | not attempted | no | $0 |

Claims tested:
1. *"Per-family 0 does not apply to Spot"* — untestable as-is: the spot regional cap (3) is below the smallest GPU VM (4 vCPU), so it blocks first.
2. *"AML low-priority is a separate nonzero quota"* — **false on this offer**: it is a separate quota, but 0 in all 15 regions.

**Unblock:** raise Total Regional Low-priority vCPUs to 8 in southcentralus (or southeastasia / centralindia) via the portal (Quotas → Compute → region → Total Regional Low-priority vCPUs → New quota request → 8). The API path is throttled. Once ≥ 4, run §3 of the probe prompt (one spot NC4as_T4_v3, ≤ 25 min, < $1).

## 7. Drafts (not filed)

**Spot quota (if the portal request goes to support):** Subscription faf17491-…, Compute-VM (cores-vCPUs), region South Central US, quota "Total Regional Low-priority vCPUs" 3 → 8. Justification: Research pretraining pilot on checkpointed, preemptible jobs; Spot VMs only, so no dedicated GPU capacity is requested.

**Azure ML (Service type: Machine Learning, problem type Quota):** South Central US — Total Cluster Low Priority Regional vCPUs 0 → 24; Standard NCASv3_T4 Family Cluster Dedicated vCPUs 0 → 8; Standard NCADSA100v4 Family Cluster Dedicated vCPUs 0 → 24. Same justification, low-priority preferred.

**Container Apps:** Quota Management System → Azure Container Apps → West US 3 — "Managed Environment Consumption T4 Gpus" 0 → 2; "Subscription NCA 100 GPUs" 0 → 1. Justification as above.

**Note to YC's Microsoft partnership contact:** "Our Microsoft for Startups sponsored subscription (faf17491-…) has GPU quotas of 0 (and Spot capped at 3 vCPUs), and capacity support declined GPU allocations for this offer type (SR 2611180030004963). Could the startup programme grant an exception — ideally Spot/low-priority T4 or A100 quota in South Central US — so we can use our credits for checkpointed pretraining runs?"
