# 2026-12-04 (user: "开始跑"): stage-1 probabilities on the TRAINING split for the 3D-CNN second stage.
# Same members as the best validation fusion V3+cor+sag (v3ens46_tta4, core8_tta4, sage6_tta4), via
# ensemble_views.py infer --split train (self-test 04:20: V3 through this path reproduces its saved validation masks
# voxel for voxel). V3 first: it is needed in any design; cor / sag follow. Nothing is started afterwards.
# Note: the models were trained on these visits, so probabilities are overconfident (handled in the second stage).
$ErrorActionPreference = 'Stop'
$runs = 'D:\Novo nordisk project\outputs\met_seg'
$tools = 'D:\Novo nordisk project\tools\met_seg'
$py = 'D:\conda_envs\gpu312\python.exe'
$logs = Join-Path $runs 'gpu_queue'
$log = "$logs\chain_v3tri_train.log"
$env:PYTHONIOENCODING = 'utf-8'; $env:CUDA_MEMORY_FRACTION = '0.90'; $env:GPU_SERIAL_EMPTY_CACHE = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'max_split_size_mb:256'
function Log([string]$m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File $log -Append -Encoding utf8 }

$jobs = @(
    @('v3tr',  "$runs\v3_combined_070mm",                @('4', '6')),
    @('cortr', "$runs\v4_z070_s5_e8_anatomy_coronal",    @('8')),
    @('sagtr', "$runs\v4_z070_s5_e6_anatomy_sagittal",   @('6'))
)
foreach ($j in $jobs) {
    $member, $run, $epochs = $j
    $name = "infer_$member"
    Log "start $name"
    $a = @("`"$tools\run_low_priority.py`"", "`"$tools\gpu_serial.py`"", "`"$tools\ensemble_views.py`"", 'infer',
           '--member', $member, '--run', "`"$run`"", '--split', 'train', '--epochs') + $epochs
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $tools -WindowStyle Hidden -PassThru -Wait `
         -RedirectStandardOutput "$logs\$name.out.log" -RedirectStandardError "$logs\$name.err.log"
    Log "end $name exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "chain STOPPED at $name"; exit 1 }
}
Log 'chain DONE'
