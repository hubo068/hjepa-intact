# Shared by deploy.ps1, status.ps1 and the two fetch scripts.
# Parameters and HJEPA_KEY / HJEPA_SERVER override this machine's optional defaults.
$settingsPath = Join-Path $PSScriptRoot '.server_automation/server.psd1'
if ((-not $Key -or -not $Server) -and (Test-Path -LiteralPath $settingsPath -PathType Leaf)) {
    $localSettings = Import-PowerShellDataFile -LiteralPath $settingsPath
    if (-not $Key) { $Key = $localSettings.Key }
    if (-not $Server) { $Server = $localSettings.Server }
}
if (-not $Key -or -not $Server) {
    throw 'Pass -Key and -Server, or set HJEPA_KEY and HJEPA_SERVER.'
}
