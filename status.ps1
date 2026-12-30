param([string]$Key=$env:HJEPA_KEY,
      [string]$Server=$env:HJEPA_SERVER,
      [string]$ResearchId)
$ErrorActionPreference="Stop"
if ($ResearchId) {
    $entry=Join-Path $PSScriptRoot 'deploy.ps1'
    & $entry -Stage research -Action status -ResearchId $ResearchId -Remote -Key $Key -Server $Server
    return
}
. (Join-Path $PSScriptRoot "server-settings.ps1")
$cmd=@'
set -e
cd /data/hubo/H-JEPA+INTACT
date -Is
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for f in logs/*.log; do echo "$f"; tail -10 "$f" | cut -c 1-1400; if test -f "${f%.log}.exit"; then cat "${f%.log}.exit"; fi; done
ls -l artifacts/v01/ | tail -16
for f in logs/*.replay; do if test -f "$f"; then tail -6 "$f" | cut -c 1-300; fi; done
find runs -name '*.json' -o -name '*.pt' | sort | tail -25
'@
ssh -i $Key -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 $Server ($cmd.Replace("`r",""))
if($LASTEXITCODE){throw 'Status failed'}
