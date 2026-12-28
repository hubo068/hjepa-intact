param([Parameter(Mandatory)][ValidateSet('prepare','train','diagnose','observe','sync','extract04','fit04','physics04','eval04','bridge04','adapt04','trajectory04','isaac04','grasp04','sort04')][string]$Stage,
      [string]$Key=$env:HJEPA_KEY,
      [string]$Server=$env:HJEPA_SERVER)
$ErrorActionPreference="Stop"
. (Join-Path $PSScriptRoot "server-settings.ps1")
Set-Location -LiteralPath $PSScriptRoot
$arguments=@("-i",$Key,"-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15")
$project="/data/hubo/H-JEPA+INTACT"
$run=$Stage+"_"+(Get-Date -Format "yyyyMMdd_HHmmss")
New-Item -ItemType Directory -Path tmp -Force | Out-Null
$archive="tmp/$run.tar.gz"
$files=@(Get-ChildItem -File | Where-Object { $_.Extension -in '.py','.sh','.md','.pdf' -or $_.Name -eq 'V04_release.svg' } | Select-Object -ExpandProperty Name)
tar -czf $archive -- @files
if($LASTEXITCODE){throw 'Local archive failed'}
$hash=(Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
scp @arguments $archive "${Server}:$project/uploads/$run.tar.gz"
if($LASTEXITCODE){throw 'Upload failed'}
$cmd=@"
set -eu
cd '$project'
echo '$hash  uploads/$run.tar.gz' | sha256sum -c -
mkdir uploads/$run
tar -xzf uploads/$run.tar.gz -C uploads/$run
cp uploads/$run/*.py uploads/$run/*.sh src/
cp uploads/$run/*.pdf uploads/$run/*.md docs/
if test -f uploads/$run/V04_release.svg; then cp uploads/$run/V04_release.svg docs/; fi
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
