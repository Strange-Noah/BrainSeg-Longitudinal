# 2026-12-04: stage-2 refiner pipeline (docs/stage2_refiner_design.md). Not started automatically.
#   1. wait for the training-split stage-1 inference chain (chain_v3tri_train, all three members)
#   2. extract training patches (CPU, 2 workers, resumable)
#   3. with -Train: model selection run on folds 1-4 (fold 0 held out), GPU, duty from gpu_duty.txt
#   4. with -Train: tables on the fold-0 held-out training visits for a few epochs + score (CPU-side scoring)
# The final all-visit retrain and the official validation evaluation are separate, decided after step 4.
param([int]$WaitPid = 47952, [switch]$Train, [int]$Epochs = 30, [string]$Name = 'r1_f0')
$ErrorActionPreference = 'Stop'
$runs = 'D:\Novo nordisk project\outputs\met_seg'
$tools = 'D:\Novo nordisk project\tools\met_seg'
$s2 = "$tools\stage2"
$py = 'D:\conda_envs\gpu312\python.exe'
$logs = Join-Path $runs 'gpu_queue'
$log = "$logs\chain_stage2.log"
$env:PYTHONIOENCODING = 'utf-8'
function Log([string]$m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File $log -Append -Encoding utf8 }
function Step([string]$name, [string[]]$a, [switch]$Gpu) {
    Log "start $name"
    if ($Gpu) { $env:CUDA_VISIBLE_DEVICES = ''; $env:CUDA_MEMORY_FRACTION = '0.90'; $env:PYTORCH_CUDA_ALLOC_CONF = 'max_split_size_mb:256' }
    else { $env:CUDA_VISIBLE_DEVICES = '-1' }
    # not via run_low_priority.py: its runpy launch breaks Windows spawn workers (functions defined in __main__);
    # priority is set here instead and inherited by the worker processes
    $p = Start-Process -FilePath $py -ArgumentList (@('-B') + $a) -WorkingDirectory $s2 `
         -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logs\s2_$name.out.log" -RedirectStandardError "$logs\s2_$name.err.log"
    $null = $p.Handle  # keep the handle so ExitCode is available after WaitForExit (Windows PowerShell quirk)
    try { $p.PriorityClass = 'BelowNormal' } catch { Log "warning: could not lower priority of $name" }
    $p.WaitForExit()
    Log "end $name exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "chain STOPPED at $name"; exit 1 }
}

Log "chain start (WaitPid $WaitPid, Train $Train)"
if ($WaitPid -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) { Wait-Process -Id $WaitPid }
$tri = Get-Content "$logs\chain_v3tri_train.log" -Tail 2
if (-not ($tri -match 'chain DONE')) { Log "stage-1 training inference not DONE: $tri"; Log 'chain STOPPED'; exit 1 }
Step 'extract' @("`"$s2\extract.py`"", '--workers', '2')
if ($Train) {
    Step "train_$Name" @("`"$s2\train.py`"", '--name', $Name, '--holdout-fold', '0', '--epochs', "$Epochs") -Gpu
    foreach ($e in @([int]($Epochs / 3) - 1, [int](2 * $Epochs / 3) - 1, $Epochs - 1)) {
        $out = "${Name}_f0hold_e$e"
        Step "tables_$out" @("`"$s2\infer_eval.py`"", 'tables', '--run', $Name, '--epoch', "$e", '--split', 'train', '--fold', '0', '--out', $out, '--workers', '2') -Gpu
        Step "score_$out" @("`"$s2\infer_eval.py`"", 'score', '--out', $out)
    }
    Step 'tables_baseline_f0hold' @("`"$s2\infer_eval.py`"", 'tables', '--baseline', '--split', 'train', '--fold', '0', '--out', 'baseline_f0hold', '--workers', '2')
    Step 'score_baseline_f0hold' @("`"$s2\infer_eval.py`"", 'score', '--out', 'baseline_f0hold')
}
Log 'chain DONE'
