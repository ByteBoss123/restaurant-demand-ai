// Azure resources for restaurant-demand-ai.
// Deploy:  az deployment group create -g <rg> -f azure/infra/main.bicep -p prefix=<short-unique-name>
//
// - ADLS Gen2 storage: landing (uploaded CSVs) and raw (Parquet written by Data Factory)
// - Azure Data Factory with a system-assigned managed identity (no storage keys)
// - Key Vault (RBAC mode) holding the forecast API key
// - Azure AI Foundry resource + project with a gpt-4o-mini deployment for the assistant
// - Log Analytics workspace receiving Data Factory run logs

@description('Short prefix, 3-11 lowercase letters or digits only (no hyphens), used in resource names')
@minLength(3)
@maxLength(11)
param prefix string

param location string = resourceGroup().location

@description('Object id of the person deploying, granted Key Vault Secrets Officer and Foundry user roles')
param deployerObjectId string

@secure()
@description('Key the forecast API expects in the X-API-Key header')
param apiKey string

param modelName string = 'gpt-4o-mini'
param modelVersion string = '2024-07-18'

var suffix = uniqueString(resourceGroup().id)
var storageName = toLower('${prefix}st${take(suffix, 8)}')

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-logs'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageName
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    isHnsEnabled: true
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    supportsHttpsTrafficOnly: true
  }
}

resource blob 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource landing 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blob
  name: 'landing'
}

resource raw 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blob
  name: 'raw'
}

resource adf 'Microsoft.DataFactory/factories@2018-06-01' = {
  name: '${prefix}-adf-${take(suffix, 6)}'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {}
}

resource adfDiag 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = {
  name: 'to-log-analytics'
  scope: adf
  properties: {
    workspaceId: logs.id
    logs: [
      { category: 'PipelineRuns', enabled: true }
      { category: 'ActivityRuns', enabled: true }
      { category: 'TriggerRuns', enabled: true }
    ]
  }
}

// Built-in role ids
var blobDataContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var kvSecretsOfficer = 'b86a8fe4-44ce-4948-aee5-eccb2c155cd7'
var cogServicesOpenAIUser = '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd'

// Least privilege: Data Factory can read/write blobs in this one storage account only.
resource adfBlobRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, adf.id, blobDataContributor)
  scope: storage
  properties: {
    principalId: adf.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobDataContributor)
  }
}

resource deployerBlobRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, deployerObjectId, blobDataContributor)
  scope: storage
  properties: {
    principalId: deployerObjectId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobDataContributor)
  }
}

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: '${prefix}-kv-${take(suffix, 6)}'
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    publicNetworkAccess: 'Enabled'
  }
}

resource apiKeySecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: kv
  name: 'forecast-api-key'
  properties: { value: apiKey }
}

resource deployerKvRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(kv.id, deployerObjectId, kvSecretsOfficer)
  scope: kv
  properties: {
    principalId: deployerObjectId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', kvSecretsOfficer)
  }
}

resource foundry 'Microsoft.CognitiveServices/accounts@2025-06-01' = {
  name: '${prefix}-foundry-${take(suffix, 6)}'
  location: location
  kind: 'AIServices'
  sku: { name: 'S0' }
  identity: { type: 'SystemAssigned' }
  properties: {
    allowProjectManagement: true
    customSubDomainName: '${prefix}-foundry-${take(suffix, 6)}'
    disableLocalAuth: true // Entra ID only, no API keys
    publicNetworkAccess: 'Enabled'
  }
}

resource project 'Microsoft.CognitiveServices/accounts/projects@2025-06-01' = {
  parent: foundry
  name: '${prefix}-restaurant-demand'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    displayName: 'Restaurant demand assistant'
  }
}

resource model 'Microsoft.CognitiveServices/accounts/deployments@2025-06-01' = {
  parent: foundry
  name: modelName
  sku: { name: 'GlobalStandard', capacity: 10 }
  properties: {
    model: { format: 'OpenAI', name: modelName, version: modelVersion }
  }
}

resource deployerFoundryRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(foundry.id, deployerObjectId, cogServicesOpenAIUser)
  scope: foundry
  properties: {
    principalId: deployerObjectId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', cogServicesOpenAIUser)
  }
}

output storageAccount string = storage.name
output dataFactory string = adf.name
output keyVault string = kv.name
output foundryEndpoint string = 'https://${foundry.properties.customSubDomainName}.openai.azure.com/'
output modelDeployment string = model.name
