# Run random + channel-greedy baselines for SNR = 0, 5, 10, 15, 20.
# Put evaluate_semantic_ofdma_cached_test_channel_only_ssim_lpips_baselines.py in your project root first.

$Snrs = @(0, 5, 10, 15, 20)
$Modes = @(
  "random",
  "channel_greedy",
  "channel_greedy_balanced"
)

foreach ($mode in $Modes) {
  foreach ($snr in $Snrs) {
    $saveDir = ".\final_test_result\baseline_${mode}_snr${snr}"
    Write-Host "========================================"
    Write-Host "Running mode=$mode, snr=$snr, save_dir=$saveDir"
    Write-Host "========================================"

    python .\evaluate_semantic_ofdma_cached_test_channel_only_ssim_lpips_baselines.py `
      --checkpoint_path .\checkpoints\channel_only_stage_d_gain\best.pt `
      --patch_scores_dir .\precomputed_patch_scores `
      --eval_split val `
      --num_eval_batches 100 `
      --num_save_batches 2 `
      --save_max_pairs 4 `
      --save_dir $saveDir `
      --eval_alloc_mode $mode `
      --eval_channel_beta_mode random `
      --eval_channel_beta_min 0.2 `
      --eval_channel_beta_max 4.0 `
      --snr $snr
  }
}
