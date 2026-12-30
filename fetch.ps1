param([string]$Key=$env:HJEPA_KEY,
      [string]$Server=$env:HJEPA_SERVER,
      [string]$ResearchId, [string]$Approve)
$ErrorActionPreference="Stop"
if ($ResearchId) {
    $entry=Join-Path $PSScriptRoot 'deploy.ps1'
    if ($Approve) {
        & $entry -Stage research -Action release -ResearchId $ResearchId -Approve $Approve -Remote -Key $Key -Server $Server
        return
    }
    & $entry -Stage research -Action fetch -ResearchId $ResearchId -Remote -Key $Key -Server $Server
    return
}
. (Join-Path $PSScriptRoot "server-settings.ps1")
Set-Location -LiteralPath $PSScriptRoot
$arguments=@("-i",$Key,"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15")
$project="/data/hubo/H-JEPA+INTACT"
$cmd=@'
set -eo pipefail
cd /data/hubo/H-JEPA+INTACT
find artifacts logs runs cache -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.jpg' -o -name '*.mp4' -o -name '*.csv' -o -name '*.exit' -o -name '*.sha256' \) -print0 | sort -z | tar --null -T - -czf uploads/review.tar.gz
sha256sum uploads/review.tar.gz
'@
$resp=ssh @arguments $Server ($cmd.Replace("`r",""))
if($LASTEXITCODE){throw 'Results archive failed'}
New-Item -ItemType Directory -Path results -Force | Out-Null
scp @arguments "${Server}:$project/uploads/review.tar.gz" tmp/review.tar.gz
if($LASTEXITCODE){throw 'Download failed'}
if((Get-FileHash tmp/review.tar.gz -Algorithm SHA256).Hash -ne ($resp -split ' ')[0]){throw 'Checksum failed'}
tar -xzf tmp/review.tar.gz -C results
if($LASTEXITCODE){throw 'Extraction failed'}
Write-Output $resp
