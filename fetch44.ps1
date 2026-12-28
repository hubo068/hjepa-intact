param([string]$Key=$env:HJEPA_KEY,
      [string]$Server=$env:HJEPA_SERVER,
      [ValidateSet('v044','v045','v050')][string]$Version="v044")
$ErrorActionPreference="Stop"
. (Join-Path $PSScriptRoot "server-settings.ps1")
Set-Location -LiteralPath $PSScriptRoot
$arguments=@("-i",$Key,"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15")
$project="/data/hubo/H-JEPA+INTACT"
$remote="$project/runs/${Version}_report"
$dest="results/runs/${Version}_report"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$manifest=ssh @arguments $Server "cd '$remote' && shopt -s nullglob && sha256sum *.csv *.json *.png *.mp4"
if($LASTEXITCODE){throw "Manifest unavailable"}
foreach($line in $manifest){
    if ($line -notmatch '^([a-f0-9]{64})  ([a-zA-Z0-9_]+\.(?:csv|json|png|mp4))$') {throw "Unexpected report file"}
    $expected=$Matches[1]
    $name=$Matches[2]
    if((Test-Path -LiteralPath "$dest/$name") -and ((Get-FileHash -LiteralPath "$dest/$name").Hash -eq $expected)){continue}
    scp @arguments "${Server}:$remote/$name" "$dest/$name"
    if($LASTEXITCODE){throw 'Download failed'}
    if((Get-FileHash -LiteralPath "$dest/$name").Hash -ne $expected){throw "$name checksum failed"}
}
$manifest | Set-Content "$dest/checksums.sha256" -Encoding ascii
Get-ChildItem -LiteralPath $dest | Select-Object Name,Length
