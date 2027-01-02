# Dot-sourced by deploy.ps1 from the project root. No remote shell from a plan.
if (-not $PythonExe) {
    $bundled = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundled) { $PythonExe=$bundled } else { $PythonExe='python' }
}
if ($Action -in 'run','release' -and $Approve -cnotmatch '^[0-9a-f]{64}$') { throw 'Need exact frozen digest' }
if ($ResearchId -cnotmatch '^[a-z][a-z0-9_]{2,60}$') {throw 'Invalid run ID'}
if ($Protocol81) {
    $eight=($ResearchId -cin 'v056_scene121','v056_fit122','v056_dev123','v056_roots123','v056_pair124','v06_fit127','v06_dev127','v06_pair127','v06_mt128','v06_mtdev128','v06_mtpair128')
    $branch120=($ResearchId -ceq 'v056_branch120')
    $response119=($ResearchId -ceq 'v056_response119')
    $seventh=($ResearchId -cin 'v056_fit116','v056_dev117','v056_roots117','v056_pair118')
    $spatial112=($ResearchId -cin 'v056_fit112','v056_dev113','v056_roots113','v056_pair114','v056_shadow115')
    $goal107=($ResearchId -cin 'v056_fit107','v056_dev108','v056_roots108','v056_pair109','v056_detail110')
    $goal105=($ResearchId -cin 'v056_goal105','v056_sweep106')
    $third100=($ResearchId -in 'v056_fork100','v056_fit101','v056_dev102','v056_roots103','v056_repair103','v056_pair104')
    $second96=($ResearchId -in 'v056_replay96','v056_fit97','v056_dev98','v056_roots98','v056_pair99')
    $original90=($ResearchId -in 'v056_core90','v056_push90','v056_fit92','v056_roots93','v056_pair93')
    if ($Protocol72 -or (-not $eight -and -not $branch120 -and -not $response119 -and -not $seventh -and -not $spatial112 -and -not $goal107 -and -not $goal105 -and -not $third100 -and $ResearchId -cnotmatch '^v0(56|6)_[a-z]+[0-9]{2}$')) {throw 'Expected a registered study ID'}
    if ($Action -notin 'freeze','run','fetch','review055') {throw 'Unsupported campaign action'}
    if ($Action -in 'freeze','run' -and -not $Remote) {throw 'Study execution is A10-only'}
    if ($Action -eq 'review055') {
        if ($eight) {
            & $PythonExe -B -X utf8 -m experiments review121.py release $ResearchId
        } elseif ($branch120) {
            & $PythonExe -B -X utf8 -m experiments review120.py release $ResearchId
        } elseif ($response119) {
            & $PythonExe -B -X utf8 -m experiments review119.py release $ResearchId
        } elseif ($seventh) {
            & $PythonExe -B -X utf8 -m experiments review118.py release $ResearchId
        } elseif ($spatial112) {
            & $PythonExe -B -X utf8 -m experiments review114.py release $ResearchId
        } elseif ($goal107) {
            & $PythonExe -B -X utf8 -m experiments review109.py release $ResearchId
        } elseif ($goal105) {
            & $PythonExe -B -X utf8 -m experiments review105.py release $ResearchId
        } elseif ($third100) {
            & $PythonExe -B -X utf8 -m experiments review104.py release $ResearchId
        } elseif ($second96) {
            & $PythonExe -B -X utf8 -m experiments review99.py release $ResearchId
        } elseif ($original90) {
            & $PythonExe -B -X utf8 -m experiments review94.py release $ResearchId
        } else {
            & $PythonExe -B -X utf8 -m experiments review88.py release $ResearchId
        }
        if ($LASTEXITCODE) {throw 'Study release failed'}
        return
    }
}
if ($Protocol72 -and $Action -eq 'review055') {
    if ($ResearchId -cne 'v055i_score' -or $Remote) {throw 'Use the local v055i_score release gate'}
    & $PythonExe -B -X utf8 -m experiments review78.py release
    if ($LASTEXITCODE) {throw 'Campaign release failed'}
    return
}
if ($Action -in 'review055','doctor' -or (-not $Remote -and $Action -in 'freeze','run','drill','status')) {
    $options=@('-B','-X','utf8','-m','experiments','research',$Action,'--id',$ResearchId)
    if ($Inject) {$options+='--inject'}
    if ($Plan) {$options+=@('--plan',$Plan)}
    if ($Approve) {$options+=@('--approve',$Approve)}
    & $PythonExe @options
    if ($LASTEXITCODE) {throw "Local research gate stopped at $Action"}
    return
}
. ./server-settings.ps1
$project='/data/hubo/H-JEPA+INTACT'
$connect=@('-i',$Key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15')
$token=[guid]::NewGuid().ToString('N')
$location="uploads/research_$token"
$prefix="set -eu; set -C; cd '$project'; test ""`$(pwd -P)"" = '$project'; test ""`$(readlink -f data)"" = /data/hubo/maniparena; for d in src uploads runs logs; do test ""`$(realpath `$d)"" = ""$project/`$d""; done; source src/env.sh; export PYTHONPATH=`$PWD/src:`$PWD/runtime/traj04:`$PWD/runtime/v04 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl"
function Invoke-ResearchRemote([string]$Command) {
    ssh @connect $Server ($prefix+"; "+$Command.Replace("`r",""))
    if ($LASTEXITCODE) {throw "Remote $Action failed"}
}
if ($Action -eq 'inventory') {
    Invoke-ResearchRemote "python -B src/science_remote.py --inventory"
    return
}
if ($Action -eq 'install') {
    # Only these helpers, excluding active runs, with prior sources kept for comparison.
    $files=Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter '*.py'
    $list=foreach ($f in $files) {
        if ($f.Name -cnotmatch '^[a-z0-9_]+\.py$') {throw 'Unexpected module name'}
        (Get-FileHash -LiteralPath $f.FullName).Hash.ToLowerInvariant()+'  '+$f.Name
    }
    Invoke-ResearchRemote "mkdir $location"
    scp @connect @($files.FullName) "${Server}:$project/$location/"
    if ($LASTEXITCODE) {throw 'Stage upload failed'}
    $lines=$list -join "`n"
    Invoke-ResearchRemote @"
cd $location
sha256sum --quiet -c - <<'MANIFEST'
$lines
MANIFEST
cd ../..
python -B $location/science_remote.py
"@
    return
}
if (($Protocol72 -or $Protocol81) -and $Action -eq 'fetch') {
    if ($Protocol81) {
        $branch=$ResearchId
        $exporter='dump81.py'
        if ($ResearchId -in 'v056_anchor89','v056_expand89') { $exporter='export89.py' }
        $folder='results/research81'
        if ($original90) { $exporter='export94.py' }
        if ($second96) { $exporter='export99.py' }
        if ($eight) { $exporter='export121.py' }
        if ($branch120) { $exporter='export120.py' }
        if ($response119) { $exporter='export119.py' }
        if ($seventh) { $exporter='export118.py' }
        if ($spatial112) { $exporter='export114.py' }
        if ($goal107) { $exporter='export109.py' }
        if ($goal105) { $exporter='export105.py' }
        if ($third100) { $exporter='export104.py' }
    } else {
        if ($ResearchId -cnotmatch '^v055i_([a-z]+)$') {throw 'Expected v055i_<branch>'}
        $branch=$Matches[1]
        $exporter='dump72.py'
        $folder='results/v055i'
    }
    $reply=Invoke-ResearchRemote "python -B src/$exporter export $branch"
    if ($reply -cnotmatch "^([a-f0-9]{64}) (uploads/${ResearchId}_[a-f0-9]{64}\.zip)$") {throw 'Unexpected campaign export'}
    $expected=$Matches[1]
    $file=$Matches[2]
    $target="$folder/$ResearchId.zip"
    foreach($item in @('results',$folder,$target)) {
        if ((Test-Path -LiteralPath $item) -and (Get-Item -Force -LiteralPath $item).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
            throw 'Redirected evidence path'
        }
    }
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    if (-not (Test-Path -LiteralPath $target)) {
        foreach ($attempt in 1,2) {
            $temporary="$target.$token.$attempt.part"
            scp @connect "${Server}:$project/$file" $temporary
            if ($LASTEXITCODE -eq 0 -and (Get-FileHash -LiteralPath $temporary).Hash -eq $expected) {
                Move-Item -LiteralPath $temporary -Destination $target
                break
            }
        }
    }
    & $PythonExe -B -X utf8 -m experiments $exporter unpack $branch $target $expected
    if ($LASTEXITCODE) {throw 'Campaign delivery failed'}
    if ($Protocol81) {
        if ($ResearchId -in 'v056_confirm82','v056_control85','v056_expand89') {
            $proof="$folder/$ResearchId.trace.json"
            if ((Test-Path -LiteralPath $proof) -and (Get-Item -Force -LiteralPath $proof).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw 'Redirected trace'
            }
            if (-not (Test-Path -LiteralPath $proof)) {
                $json=Invoke-ResearchRemote "CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 python -B src/trace87.py $ResearchId"
                $result=$json | ConvertFrom-Json
                if ($result.task -cne $ResearchId) {throw 'Diagnostic receipt mismatch'}
                Set-Content -LiteralPath "$proof.$token.part" -Value $json -Encoding utf8
                Move-Item -LiteralPath "$proof.$token.part" -Destination $proof
            }
        }
        if ($ResearchId -ceq 'v056_control85') {
            $follow="$folder/$ResearchId.drift.json"
            if ((Test-Path -LiteralPath $follow) -and (Get-Item -Force -LiteralPath $follow).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw 'Redirected post hoc receipt'
            }
            if (-not (Test-Path -LiteralPath $follow)) {
                $json=Invoke-ResearchRemote "CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 python -B src/drift89.py"
                $result=$json | ConvertFrom-Json
                if (-not $result.red -or -not $result.first) {throw 'Incomplete drift diagnostic'}
                Set-Content -LiteralPath "$follow.$token.part" -Value $json -Encoding utf8
                Move-Item -LiteralPath "$follow.$token.part" -Destination $follow
            }
        }
        if ($ResearchId -ceq 'v056_pair93') {
            $red="$folder/$ResearchId.red95.json"
            if ((Test-Path -LiteralPath $red) -and (Get-Item -Force -LiteralPath $red).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                throw 'Redirected red block diagnostic'
            }
            if (-not (Test-Path -LiteralPath $red)) {
                $json=Invoke-ResearchRemote "CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 python -B src/red95.py"
                $result=$json | ConvertFrom-Json
                if ($result.task -cne $ResearchId -or $result.rows.Count -ne 480) {throw 'Incomplete red block diagnostic'}
                Set-Content -LiteralPath "$red.$token.part" -Value $json -Encoding utf8
                Move-Item -LiteralPath "$red.$token.part" -Destination $red
            }
        }
        if ($eight) {
            & $PythonExe -B -X utf8 -m experiments review121.py receipt $ResearchId
        } elseif ($branch120) {
            & $PythonExe -B -X utf8 -m experiments review120.py receipt $ResearchId
        } elseif ($response119) {
            & $PythonExe -B -X utf8 -m experiments review119.py receipt $ResearchId
        } elseif ($seventh) {
            & $PythonExe -B -X utf8 -m experiments review118.py receipt $ResearchId
        } elseif ($spatial112) {
            & $PythonExe -B -X utf8 -m experiments review114.py receipt $ResearchId
        } elseif ($goal107) {
            & $PythonExe -B -X utf8 -m experiments review109.py receipt $ResearchId
        } elseif ($goal105) {
            & $PythonExe -B -X utf8 -m experiments review105.py receipt $ResearchId
        } elseif ($third100) {
            & $PythonExe -B -X utf8 -m experiments review104.py receipt $ResearchId
        } elseif ($second96) {
            if ($ResearchId -in 'v056_dev98','v056_pair99') {
                $diagnostics=@{explain="explain99.py $ResearchId"}
                $expectedRows=120
                if ($ResearchId -ceq 'v056_pair99') {
                    $diagnostics.carry='carry99.py'
                    $expectedRows=280
                }
                foreach ($key in $diagnostics.Keys) {
                    $out="$folder/$ResearchId.$key.json"
                    if (Test-Path -LiteralPath $out) {
                        if ((Get-Item -Force -LiteralPath $out).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
                            throw 'Redirected supplement II diagnostic'
                        }
                        continue
                    }
                    $json=Invoke-ResearchRemote "CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 python -B src/$($diagnostics[$key])"
                    $result=$json | ConvertFrom-Json
                    $n=if ($key -eq 'carry') {3*$expectedRows} else {$expectedRows}
                    if ($result.task -cne $ResearchId -or $result.rows.Count -ne $n) {throw "Incomplete $key diagnostic"}
                    Set-Content -LiteralPath "$out.$token.part" -Value $json -Encoding utf8
                    Move-Item -LiteralPath "$out.$token.part" -Destination $out
                }
            }
            & $PythonExe -B -X utf8 -m experiments review99.py receipt $ResearchId
        } elseif ($original90) {
            & $PythonExe -B -X utf8 -m experiments review94.py receipt $ResearchId
        } else {
            & $PythonExe -B -X utf8 -m experiments review88.py receipt $ResearchId
        }
        if ($LASTEXITCODE) {throw 'Campaign verification failed'}
        return
    }
    $scope = if ($branch -ceq 'score') {'all'} else {$branch}
    & $PythonExe -B -X utf8 -m experiments review78.py $scope
    if ($LASTEXITCODE) {throw 'Campaign receipt or independent scoring failed'}
    return
}
if ($Action -in 'fetch','release') {
    $name='isaac.json'
    if ($Action -eq 'release') {
        $name='trial.zip'
        $reply=Invoke-ResearchRemote "python -B src/science_entry.py exporttrial --id $ResearchId --approve $Approve"
        if ($reply -cnotmatch "^([a-f0-9]{64}) (uploads/trial_${ResearchId}_$Approve\.zip)$") {throw 'Unexpected trial export'}
    } else {
        $reply=Invoke-ResearchRemote "python -B src/science_entry.py export --id $ResearchId"
        if ($reply -cnotmatch "^([a-f0-9]{64}) (runs/research/$ResearchId/attempts/audit/[12]/out/isaac\.json)$") {throw 'Unexpected export'}
    }
    $expected=$Matches[1]
    $file=$Matches[2]
    $folder="results/research/$ResearchId"
    foreach ($item in @('results','results/research',$folder,"$folder/$name","$folder/$name.sha256")) {
        if ((Test-Path -LiteralPath $item) -and (Get-Item -Force -LiteralPath $item).Attributes.HasFlag([IO.FileAttributes]::ReparsePoint)) {
            throw "Indirect local destination $item"
        }
    }
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    $target="$folder/$name"
    if (-not (Test-Path -LiteralPath $target)) {
        foreach ($attempt in 1,2) {
            $partial="$target.$token.$attempt.part"
            scp @connect "${Server}:$project/$file" $partial
            if ($LASTEXITCODE -eq 0 -and (Get-FileHash -LiteralPath $partial).Hash -eq $expected) {
                Move-Item -LiteralPath $partial -Destination $target
                break
            }
            Start-Sleep -Seconds 2
        }
    }
    if (-not (Test-Path -LiteralPath $target) -or (Get-FileHash -LiteralPath $target).Hash -ne $expected) {
        throw 'Transfer mismatch. Preserved prior evidence and incomplete artifacts.'
    }
    Set-Content -LiteralPath "$target.sha256" -Value $expected -Encoding ascii
    Write-Output "Verified $expected"
    if ($Action -eq 'release') {
        & $PythonExe -B -X utf8 -m experiments research release --id $ResearchId --approve $Approve
        if ($LASTEXITCODE){throw 'Local release gate failed'}
    }
    return
}
$entry="python -B -u src/science_entry.py $Action --id $ResearchId"
if ($Protocol81) {
    $entry="python -B -u src/protocol81.py $Action $ResearchId"
    if ($second96) { $entry="python -B -u src/protocol96.py $Action $ResearchId" }
    if ($eight) { $entry="python -B -u src/protocol121.py $Action $ResearchId" }
    if ($branch120) { $entry="python -B -u src/branch120.py $Action $ResearchId" }
    if ($response119) { $entry="python -B -u src/response119.py $Action $ResearchId" }
    if ($seventh) { $entry="python -B -u src/protocol116.py $Action $ResearchId" }
    if ($spatial112) { $entry="python -B -u src/protocol112.py $Action $ResearchId" }
    if ($ResearchId -ceq 'v056_shadow115') { $entry="python -B -u src/diagnose115.py $Action $ResearchId" }
    if ($goal107) { $entry="python -B -u src/protocol107.py $Action $ResearchId" }
    if ($ResearchId -cin 'v056_roots108','v056_pair109') { $entry="python -B -u src/reserve111.py $Action $ResearchId" }
    if ($ResearchId -ceq 'v056_detail110') { $entry="python -B -u src/detail110.py $Action $ResearchId" }
    if ($goal105) { $entry="python -B -u src/protocol105.py $Action $ResearchId" }
    if ($ResearchId -ceq 'v056_sweep106') { $entry="python -B -u src/protocol106.py $Action $ResearchId" }
    if ($third100) { $entry="python -B -u src/protocol100.py $Action $ResearchId" }
    if ($ResearchId -ceq 'v056_roots103') { $entry="python -B -u src/prefix103.py $Action $ResearchId" }
    if ($ResearchId -ceq 'v056_repair103') { $entry="python -B -u src/rev103.py $Action $ResearchId" }
    if ($original90) { $entry="python -B -u src/protocol90.py $Action $ResearchId" }
    if ($ResearchId -in 'v056_anchor89','v056_expand89') {
        $entry="python -B -u src/extend89.py $Action $ResearchId"
    }
    if ($Action -eq 'freeze') {Invoke-ResearchRemote $entry; return}
}
if ($Protocol72) {
    if (-not $Remote -or $Action -notin 'freeze','run') {throw 'Campaign needs remote freeze or run'}
    $entry="python -B -u src/protocol72.py $Action $ResearchId"
    if ($Action -eq 'freeze') {Invoke-ResearchRemote $entry; return}
}
if ($Action -eq 'freeze') {
    $sha=& $PythonExe -B -X utf8 -m experiments research plancheck --id $ResearchId --plan $Plan
    if ($LASTEXITCODE -or $sha -cnotmatch '^[0-9a-f]{64}') { throw 'Plan check failed' }
    $fullPath=(Get-Item -LiteralPath $Plan).FullName
    Invoke-ResearchRemote "mkdir $location"
    $location+='/plan'
    scp @connect $fullPath "${Server}:$project/$location.json"
    if ($LASTEXITCODE) { throw 'Plan upload failed' }
    Invoke-ResearchRemote "echo '$sha  $location.json' | sha256sum --quiet -c -; $entry --plan $location.json"
} elseif ($Action -eq 'status') {
    Invoke-ResearchRemote $entry
} elseif ($Action -in 'audit055','run','drill') {
    if ($Action -eq 'run') {
        if ($Protocol72 -or $Protocol81) { $entry+=" $Approve" } else { $entry+=" --approve $Approve" }
    }
    if ($Action -in 'audit055','drill') { $entry="env CUDA_VISIBLE_DEVICES='' $entry" }
    $log="logs/research_${ResearchId}_$token.log"
    Invoke-ResearchRemote "nohup $entry </dev/null >$log 2>&1 & echo pid=`$! log=$log"
} else { throw 'Unsupported research action' }
