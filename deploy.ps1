param([Parameter(Mandatory)][ValidateSet('prepare','train','diagnose','observe','sync','extract04','fit04','physics04','eval04','bridge04','adapt04','trajectory04','isaac04','grasp04','sort04','research')][string]$Stage,
      [string]$Key=$env:HJEPA_KEY,
      [string]$Server=$env:HJEPA_SERVER,
      [switch]$BundleOnly,
      [ValidateSet('inventory','install','doctor','audit055','review055','status','fetch','release','freeze','run','drill')][string]$Action='doctor',
      [ValidatePattern('^[a-z][a-z0-9_]{2,60}$')][string]$ResearchId='research',
      [string]$Plan,[string]$Approve,[switch]$Remote,[switch]$Inject,
      [switch]$Protocol72,[switch]$Protocol81,
      [string]$PythonExe=$env:HJEPA_PYTHON)
$ErrorActionPreference="Stop"
if ($Stage -eq 'research') {
    if ($BundleOnly) { throw 'Use -Stage sync -BundleOnly' }
    Set-Location -LiteralPath $PSScriptRoot
    if ($ResearchId -cin 'v057_hl_a','v057_hl_b','v057_hl_c','v057_hl_pair','v057_hl_movie','v057_net_movie','v057_net_verify','v057_shift','v057_shift_audit','v057_shift50','v057_follow' -and $Action -in 'freeze','run','fetch') {
        . (Join-Path $PSScriptRoot 'experiments/v0.5.7/hl_bridge.ps1')
        return
    }
    . (Join-Path $PSScriptRoot 'experiments/shared/research/science_bridge.ps1')
    return
}
if (-not $BundleOnly) { . (Join-Path $PSScriptRoot "server-settings.ps1") }
Set-Location -LiteralPath $PSScriptRoot
$arguments=@("-i",$Key,"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15")
$project="/data/hubo/H-JEPA+INTACT"
$run=$Stage+"_"+(Get-Date -Format "yyyyMMdd_HHmmss")
New-Item -ItemType Directory -Path tmp -Force | Out-Null
$archive="tmp/$run.tar.gz"
foreach($script in 'status.ps1','fetch.ps1','experiments/shared/research/science_bridge.ps1') {
    $errors=$null
    [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path -LiteralPath $script),[ref]$null,[ref]$errors) | Out-Null
    if ($errors) { throw "$script failed to parse. $errors" }
}
python -B -m experiments research doctor | Out-Null
if($LASTEXITCODE){throw 'Project research preflight failed'}
python -B -m experiments bundle $archive
if($LASTEXITCODE){throw 'Local archive failed'}
if ($BundleOnly) { Write-Output (Resolve-Path -LiteralPath $archive).Path; return }
$hash=(Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
scp @arguments $archive "${Server}:$project/uploads/$run.tar.gz"
if($LASTEXITCODE){throw 'Upload failed'}
$cmd=@"
set -eu
cd '$project'
echo '$hash  uploads/$run.tar.gz' | sha256sum -c -
mkdir uploads/$run
tar -xzf uploads/$run.tar.gz -C uploads/$run
if test -f src/science_remote.py; then
  (source src/env.sh; python -B src/science_remote.py --guard)
fi
cp uploads/$run/*.py uploads/$run/*.sh src/
for template in uploads/$run/*.html; do
  if test -f "`$template"; then cp "`$template" src/; fi
done
cp uploads/$run/*.pdf uploads/$run/*.md docs/
if test -d uploads/$run/report_assets; then cp uploads/$run/report_assets/* docs/; fi
sed -i 's/\r$//' src/*.sh
sha256sum src/*.py src/*.sh > logs/$run.sha256
if [ '$Stage' != sync ]; then
  export RUN=$run
  nohup bash src/$Stage.sh >logs/$run.log 2>&1 </dev/null &
  echo "started $run pid=\$!"
else
  sha256sum -c logs/$run.sha256
  if compgen -G 'logs/*.models.sha256' > /dev/null; then sha256sum -c logs/*.models.sha256; fi
  ls -ld src docs/README.md artifacts/v01 data weights cache runs
fi
"@
ssh @arguments $Server ($cmd.Replace("`r","").Replace('\$!', '$!'))
if($LASTEXITCODE){throw 'Deployment failed'}
