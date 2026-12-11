# Deploys the Azure side of restaurant-demand-ai from Windows PowerShell 5.1.
# Run from the repo root:   powershell -ExecutionPolicy Bypass -File azure\deploy.ps1 -Prefix <yourprefix>
# Needs: Azure CLI (az), signed in with `az login`.
# Delete everything afterwards with:   az group delete -n rg-restaurant-demand --yes --no-wait

param(
    [Parameter(Mandatory = $true)][string]$Prefix,
    [string]$ResourceGroup = "rg-restaurant-demand",
    [string]$Location = "eastus"
)
$ErrorActionPreference = "Stop"

function Write-Utf8NoBom($Path, $Text) {
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

Write-Host "1/6 Checking sign-in and the Data Factory CLI extension"
$me = az ad signed-in-user show --query id -o tsv
if (-not $me) { throw "Run az login first." }
az extension add --name datafactory --upgrade --only-show-errors

Write-Host "2/6 Creating resource group and resources (Bicep)"
$apiKey = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
az group create -n $ResourceGroup -l $Location --only-show-errors | Out-Null
$outJson = az deployment group create -g $ResourceGroup -f azure\infra\main.bicep `
    -p prefix=$Prefix deployerObjectId=$me apiKey=$apiKey `
    --query properties.outputs -o json
$out = $outJson | ConvertFrom-Json
$st = $out.storageAccount.value
$adf = $out.dataFactory.value
$kv = $out.keyVault.value
Write-Host "   storage=$st  dataFactory=$adf  keyVault=$kv"

Write-Host "3/6 Waiting 90s for role assignments to take effect"
Start-Sleep -Seconds 90

Write-Host "4/6 Uploading the raw CSVs to the landing container (Entra ID auth, no keys)"
foreach ($f in @("air_visit_data.csv", "air_reserve.csv", "air_store_info.csv")) {
    az storage blob upload --account-name $st --container-name landing --name $f `
        --file "data\raw\$f" --auth-mode login --overwrite --only-show-errors | Out-Null
}

Write-Host "5/6 Publishing Data Factory linked service, datasets, pipeline and trigger"
$tmp = Join-Path $env:TEMP "rda_adf.json"
function Publish-Adf($kind, $file, $nameArg) {
    $raw = Get-Content $file -Raw
    $raw = $raw.Replace("<storage-account>", $st)
    $obj = $raw | ConvertFrom-Json
    Write-Utf8NoBom $tmp ($obj.properties | ConvertTo-Json -Depth 50)
    if ($kind -eq "pipeline") {
        az datafactory pipeline create -g $ResourceGroup --factory-name $adf --name $obj.name --pipeline "@$tmp" --only-show-errors | Out-Null
    } else {
        az datafactory $kind create -g $ResourceGroup --factory-name $adf $nameArg $obj.name --properties "@$tmp" --only-show-errors | Out-Null
    }
    Write-Host "   published $($obj.name)"
}
Publish-Adf "linked-service" "azure\adf\linkedService\ls_adls.json" "--linked-service-name"
Publish-Adf "dataset" "azure\adf\dataset\ds_landing_csv.json" "--dataset-name"
Publish-Adf "dataset" "azure\adf\dataset\ds_raw_parquet.json" "--dataset-name"
Publish-Adf "pipeline" "azure\adf\pipeline\pl_ingest_recruit.json" ""
Publish-Adf "trigger" "azure\adf\trigger\tr_daily.json" "--trigger-name"
az datafactory trigger start -g $ResourceGroup --factory-name $adf --name tr_daily --only-show-errors | Out-Null
Write-Host "   daily trigger started (stop it with: az datafactory trigger stop -g $ResourceGroup --factory-name $adf --name tr_daily)"

Write-Host "6/6 Running the ingest pipeline once and waiting for it"
$runId = az datafactory pipeline create-run -g $ResourceGroup --factory-name $adf --name pl_ingest_recruit --query runId -o tsv
do {
    Start-Sleep -Seconds 20
    $status = az datafactory pipeline-run show -g $ResourceGroup --factory-name $adf --run-id $runId --query status -o tsv
    Write-Host "   pipeline status: $status"
} while ($status -in @("Queued", "InProgress"))

az datafactory activity-run query-by-pipeline-run -g $ResourceGroup --factory-name $adf --run-id $runId `
    --last-updated-after (Get-Date).AddHours(-2).ToUniversalTime().ToString("o") `
    --last-updated-before (Get-Date).AddHours(1).ToUniversalTime().ToString("o") `
    --query "value[?activityType=='Copy'].{activity:activityName, status:status, rows:output.rowsCopied}" -o table

$envText = @"
AZURE_OPENAI_ENDPOINT=$($out.foundryEndpoint.value)
AZURE_OPENAI_DEPLOYMENT=$($out.modelDeployment.value)
RDA_KEY_VAULT=$kv
RDA_STORAGE_ACCOUNT=$st
RDA_DATA_FACTORY=$adf
RDA_RESOURCE_GROUP=$ResourceGroup
"@
Write-Utf8NoBom "azure\deployed.env" $envText
Write-Host "Done. Pipeline status: $status. Settings written to azure\deployed.env (no secrets in it)."
Write-Host "The API key is in Key Vault secret 'forecast-api-key'."
