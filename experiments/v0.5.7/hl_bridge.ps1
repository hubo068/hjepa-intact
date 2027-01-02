# Dot-sourced by deploy.ps1. Inventory and status use the shared research bridge.
if (-not $Remote -or $Protocol72 -or $Protocol81 -or $Plan -or $Inject -or
    $ResearchId -cnotin 'v057_hl_a','v057_hl_b','v057_hl_c','v057_hl_pair','v057_hl_movie','v057_net_movie','v057_net_verify','v057_shift','v057_shift_audit','v057_shift50','v057_follow' -or
    $Action -notin 'freeze','run','fetch') { throw 'Expected a registered remote V0.5.7 study' }
if ($Action -in 'run','fetch' -and $Approve -cnotmatch '\A[a-f0-9]{64}\z') {
    throw 'Need exact frozen digest'
}
. ./server-settings.ps1
$entry=switch -CaseSensitive ($ResearchId) {
    'v057_follow' { 'follow_trial.py' }
    'v057_shift50' { 'shift50_trial.py' }
    'v057_shift_audit' { 'shift_audit.py' }
    'v057_shift' { 'shift_trial.py' }
    'v057_net_verify' { 'net_verify.py' }
    'v057_net_movie' { 'net_record_trial.py' }
    'v057_hl_movie' { 'hl_record_trial.py' }
    default { 'hl_trial.py' }
}
$project='/data/hubo/H-JEPA+INTACT'
$connect=@('-i',$Key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15')
$token=[guid]::NewGuid().ToString('N')
$runDir="runs/research/$ResearchId"
$prefix=@"
set -eu
set -C
cd '$project'
test "`$(pwd -P)" = '$project'
test "`$(readlink -f data)" = /data/hubo/maniparena
for d in src uploads runs runs/research logs $runDir; do
    test "`$(realpath `$d)" = "$project/`$d"
done
source src/env.sh
export PYTHONPATH=`$PWD/src:`$PWD/runtime/traj04:`$PWD/runtime/v04 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
"@
function Invoke-HlRemote([string]$Command) {
    ssh @connect $Server (($prefix+"`n"+$Command).Replace("`r",""))
    if ($LASTEXITCODE) { throw "Remote $Action failed for $ResearchId" }
}

if ($Action -eq 'freeze') {
    $names=@('hl_sim.py','hl_launch.sh','hl_policy.py','hl_score.py','test_hl_score.py',
             'hl_trial.py','test_hl_policy.py')
    if ($ResearchId -cin 'v057_hl_b','v057_hl_c','v057_hl_pair') { $names+='hl_b.py' }
    if ($ResearchId -cin 'v057_hl_c','v057_hl_pair') { $names+='hl_c.py' }
    if ($ResearchId -cin 'v057_hl_movie','v057_net_movie') {
        $names+=@('hl_b.py','hl_c.py','hl_record.py','hl_record_trial.py','hl_record.sh','test_hl_record.py','test_hl_revisions.py')
    }
    if ($ResearchId -ceq 'v057_net_movie') {
        $names+=@('net_record.py','net_record.sh','net_record_trial.py','test_net_record.py')
    }
    if ($ResearchId -ceq 'v057_net_verify') {
        $names=@('net_verify.py','test_net_verify.py')
    }
    if ($ResearchId -ceq 'v057_shift') {
        $names=@('shift_record.py','shift_record.sh','shift_trial.py','test_shift_record.py')
    }
    if ($ResearchId -ceq 'v057_shift_audit') {
        $names=@('shift_audit.py','test_shift_audit.py')
    }
    if ($ResearchId -ceq 'v057_shift50') {
        $names=@('shift50_record.py','shift50_record.sh','shift50_trial.py','test_shift50_record.py')
    }
    if ($ResearchId -ceq 'v057_follow') {
        $names=@('follow_record.py','follow_record.sh','follow_trial.py','test_follow_policy.py','hl_c.py')
    }
    $files=foreach ($name in $names) {
        $f=Get-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Force
        if ($f.PSIsContainer -or $f.Name -cne $name -or $f.Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
            throw "Unexpected source $name"
        }
        $f
    }
    $manifest=($files | ForEach-Object {
        (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()+'  '+$_.Name
    }) -join "`n"
    $stageDir="uploads/${ResearchId}_$token"
    Invoke-HlRemote "test ! -e $runDir; mkdir $stageDir"
    $uploadFiles=@($files.FullName)
    scp @connect @uploadFiles "${Server}:$project/$stageDir/"
    if ($LASTEXITCODE) { throw 'V0.5.7 source upload failed' }
    if ($ResearchId -ceq 'v057_follow') {
        # The previous hl_c.py is part of the frozen baseline. Bind the new
        # implementation to a different module name without changing it.
        Invoke-HlRemote "cd $stageDir; test ! -e follow_policy.py; cp -nT hl_c.py follow_policy.py"
        $manifest=$manifest.Replace('  hl_c.py','  follow_policy.py')
        $names=$names -replace '^hl_c\.py$','follow_policy.py'
    }
    # Check the entire set before copying. Never replace a file used by an older round.
    Invoke-HlRemote @"
cd $stageDir
sha256sum --quiet -c - <<'MANIFEST'
$manifest
MANIFEST
for f in $($names -join ' '); do
    test -f "`$f" && test ! -L "`$f" || exit 1
    dst="../../src/`$f"
    test ! -L "`$dst"
    if test -e "`$dst"; then
        test -f "`$dst"
        cmp "`$f" "`$dst"
    fi
done
for f in $($names -join ' '); do
    if ! test -e "../../src/`$f"; then cp -nT "`$f" "../../src/`$f"; fi
done
cd ../../src
sha256sum --quiet -c - <<'MANIFEST'
$manifest
MANIFEST
cd ..
python -B -u src/$entry freeze $ResearchId
"@
    return
}

$check="echo '$Approve  $runDir/plan.json' | sha256sum --quiet -c -"
if ($Action -eq 'run') {
    $log="logs/research_${ResearchId}_$token.log"
    Invoke-HlRemote "$check; nohup python -B -u src/$entry run $ResearchId $Approve </dev/null >$log 2>&1 & echo pid=`$! log=$log"
    return
}

$reply=@(Invoke-HlRemote "$check; python -B src/$entry export $ResearchId $Approve")
if ($reply.Count -ne 1 -or $reply[0] -cnotmatch "\A([0-9a-f]{64}) (uploads/${ResearchId}_[0-9a-f]{64}\.zip)\z") {
    throw 'Unexpected V0.5.7 export'
}
$expected=$Matches[1]
$archive=$Matches[2]
$folder='results/v057'
$target="$folder/$ResearchId.zip"
foreach ($item in @('results',$folder,$target)) {
    if ((Test-Path -LiteralPath $item) -and (Get-Item -LiteralPath $item -Force).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
        throw "Redirected evidence path $item"
    }
}
New-Item -ItemType Directory -Path $folder -Force | Out-Null
if (-not (Test-Path -LiteralPath $target)) {
    $part="$target.$token.part"
    scp @connect "${Server}:$project/$archive" $part
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $expected) {
        throw "Transfer failed. Preserved partial evidence at $part"
    }
    Move-Item -LiteralPath $part -Destination $target
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $expected) {
    throw "Existing evidence differs at $target"
}
Write-Output "Verified $expected $target"
