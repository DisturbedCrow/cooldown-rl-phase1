#!/usr/bin/env bash
# §2 read-only inventory: VM usage, SKUs, AML usage, retail prices per region -> runs/azure/inv/
cd "$(dirname "$0")/../.."; L=scripts/azure_probe/azlog.sh; S=faf17491-b87f-4c1c-af03-dd595b71114e
R="southcentralus eastus eastus2 westus2 westus3 northcentralus centralus westeurope northeurope uksouth swedencentral southeastasia centralindia japaneast australiaeast"
o=runs/azure/inv; mkdir -p $o
for r in $R; do (
  $L vmusage-$r az vm list-usage --location $r -o json > $o/vmusage-$r.json 2>/dev/null
  $L skus-$r az vm list-skus --location $r --resource-type virtualMachines --query "[?starts_with(name,'Standard_NC')||starts_with(name,'Standard_NV')||starts_with(name,'Standard_ND')]" -o json > $o/skus-$r.json 2>/dev/null
  $L mlusage-$r az rest --method get --url "https://management.azure.com/subscriptions/$S/providers/Microsoft.MachineLearningServices/locations/$r/usages?api-version=2024-04-01" -o json > $o/mlusage-$r.json 2>$o/mlusage-$r.err
  f="serviceName eq 'Virtual Machines' and armRegionName eq '$r' and (contains(armSkuName,'NC4as_T4_v3') or contains(armSkuName,'NC8as_T4_v3') or contains(armSkuName,'NV36ads_A10_v5') or contains(armSkuName,'NC24ads_A100_v4') or contains(armSkuName,'NC40ads_H100_v5'))"
  curl -sG "https://prices.azure.com/api/retail/prices" --data-urlencode "\$filter=$f" > $o/prices-$r.json
) & done; wait
for r in westus3 swedencentral australiaeast; do
  $L aca-usage-$r az rest --method get --url "https://management.azure.com/subscriptions/$S/providers/Microsoft.App/locations/$r/usages?api-version=2024-03-01" -o json > $o/acausage-$r.json 2>$o/acausage-$r.err
  $L aca-quota-$r az quota list --scope "/subscriptions/$S/providers/Microsoft.App/locations/$r" -o json > $o/acaquota-$r.json 2>$o/acaquota-$r.err
done
echo done
