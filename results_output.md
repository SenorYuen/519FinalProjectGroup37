19:22:22 [INFO] ============================================================
19:22:22 [INFO]   ENSF 519 — Pneumonia Severity Classification
19:22:22 [INFO]   Mode   : FULL
19:22:22 [INFO]   Device : cuda
19:22:22 [INFO]   Models : ['A', 'A_prime', 'B']
19:22:22 [INFO] ============================================================
19:22:22 [INFO] 
[1/4] Downloading dataset …
19:22:22 [INFO] Dataset already present at: C:\Users\Rainb\.cache\kagglehub\datasets\mathurinache\mosmeddata-chest-ct-scans-with-covid19\versions\1
19:22:22 [INFO] 
[2/4] Discovering NIfTI files …
19:22:22 [INFO] Discovered 1110 scans — class 0 (None): 254, class 1 (Mild): 684, class 2 (Moderate): 125, class 3 (Severe): 47
19:22:22 [INFO] 
[3/4] Building DataLoaders …
19:22:22 [INFO] Dataset split — train: 780, val: 165, test: 165
19:22:22 [INFO]   Batches → train: 195, val: 42, test: 42
19:22:22 [INFO] 
[4/4] Training models …

19:22:22 [INFO] ────────────────────────────────────────────────────────────
19:22:22 [INFO]   Training: Model A — Custom CNN (scratch)
19:22:22 [INFO]   Parameters: 2,879,556 total, 2,879,556 trainable
19:23:18 [INFO]   [  1/100] train  loss 1.3189  acc 0.4423 │ val  loss 1.2691  acc 0.5152 │ 55.0s                                                             
19:23:41 [INFO]   [  2/100] train  loss 1.3025  acc 0.5051 │ val  loss 1.2640  acc 0.6242 │ 22.9s                                                             
19:24:04 [INFO]   [  3/100] train  loss 1.3195  acc 0.5282 │ val  loss 1.2633  acc 0.2848 │ 22.8s                                                             
19:24:27 [INFO]   [  4/100] train  loss 1.3120  acc 0.4987 │ val  loss 1.2363  acc 0.5939 │ 23.1s                                                             
19:24:52 [INFO]   [  5/100] train  loss 1.2874  acc 0.5397 │ val  loss 1.2205  acc 0.5879 │ 25.4s                                                             
19:25:15 [INFO]   [  6/100] train  loss 1.3095  acc 0.5346 │ val  loss 1.2396  acc 0.6182 │ 23.0s                                                             
19:25:38 [INFO]   [  7/100] train  loss 1.2967  acc 0.5346 │ val  loss 1.2521  acc 0.5636 │ 22.9s                                                             
19:26:01 [INFO]   [  8/100] train  loss 1.2898  acc 0.5590 │ val  loss 1.2266  acc 0.5576 │ 22.7s                                                             
19:26:24 [INFO]   [  9/100] train  loss 1.2772  acc 0.4974 │ val  loss 1.2733  acc 0.6182 │ 22.8s                                                             
19:26:46 [INFO]   [ 10/100] train  loss 1.2834  acc 0.5500 │ val  loss 1.2117  acc 0.6242 │ 22.8s                                                             
19:27:09 [INFO]   [ 11/100] train  loss 1.2771  acc 0.5077 │ val  loss 1.2146  acc 0.6000 │ 22.8s                                                             
19:27:32 [INFO]   [ 12/100] train  loss 1.2823  acc 0.5269 │ val  loss 1.2024  acc 0.6242 │ 22.8s                                                             
19:27:32 [INFO]   Early stopping at epoch 12.
19:27:32 [INFO]   Best val accuracy: 0.6242  (checkpoint: results\A\best_model.pt)
19:27:32 [INFO]   Evaluating on test set …
19:27:39 [INFO]   Test → accuracy: 0.6242, macro F1: 0.2431
19:27:39 [INFO] Saved metrics → results\A\metrics.json
19:27:39 [INFO] Saved confusion matrix → results\A\confusion_matrix.png
19:27:40 [INFO] Saved training curve → results\A\training_curve.png
19:27:40 [INFO] ────────────────────────────────────────────────────────────
19:27:40 [INFO]   Training: Model A′ — ResNet-18 3D (scratch)
19:27:40 [INFO]   Parameters: 33,162,052 total, 33,162,052 trainable
19:27:58 [INFO]   [  1/100] train  loss 1.3626  acc 0.4846 │ val  loss 1.8145  acc 0.2303 │ 18.0s                                                             
19:28:16 [INFO]   [  2/100] train  loss 1.3732  acc 0.4885 │ val  loss 1.3085  acc 0.6182 │ 17.9s                                                             
19:28:33 [INFO]   [  3/100] train  loss 1.3550  acc 0.5308 │ val  loss 1.4065  acc 0.1273 │ 17.9s                                                             
19:28:51 [INFO]   [  4/100] train  loss 1.3807  acc 0.4282 │ val  loss 1.2608  acc 0.6182 │ 17.9s                                                             
19:29:09 [INFO]   [  5/100] train  loss 1.3899  acc 0.4936 │ val  loss 1.2004  acc 0.5394 │ 17.8s                                                             
19:29:27 [INFO]   [  6/100] train  loss 1.3509  acc 0.5026 │ val  loss 1.2240  acc 0.5818 │ 17.9s                                                             
19:29:45 [INFO]   [  7/100] train  loss 1.3376  acc 0.4923 │ val  loss 1.4564  acc 0.2788 │ 17.9s                                                             
19:30:03 [INFO]   [  8/100] train  loss 1.3476  acc 0.4910 │ val  loss 1.3198  acc 0.6182 │ 17.6s                                                             
19:30:20 [INFO]   [  9/100] train  loss 1.3163  acc 0.5103 │ val  loss 1.3257  acc 0.6061 │ 17.8s                                                             
19:30:38 [INFO]   [ 10/100] train  loss 1.3569  acc 0.4897 │ val  loss 1.2192  acc 0.4727 │ 17.8s                                                             
19:30:56 [INFO]   [ 11/100] train  loss 1.2850  acc 0.4731 │ val  loss 1.2914  acc 0.5273 │ 17.8s                                                             
19:31:14 [INFO]   [ 12/100] train  loss 1.3077  acc 0.5192 │ val  loss 1.3034  acc 0.4000 │ 17.8s                                                             
19:31:14 [INFO]   Early stopping at epoch 12.
19:31:14 [INFO]   Best val accuracy: 0.6182  (checkpoint: results\A_prime\best_model.pt)
19:31:14 [INFO]   Evaluating on test set …
19:31:17 [INFO]   Test → accuracy: 0.6182, macro F1: 0.1910
19:31:17 [INFO] Saved metrics → results\A_prime\metrics.json
19:31:17 [INFO] Saved confusion matrix → results\A_prime\confusion_matrix.png
19:31:17 [INFO] Saved training curve → results\A_prime\training_curve.png
19:31:17 [INFO] ────────────────────────────────────────────────────────────
19:31:17 [INFO] MedicalNet weights found: weights\resnet_18_medical.pth
19:31:18 [INFO] Loading MedicalNet weights from ./weights/resnet_18_medical.pth …
19:31:18 [WARNING] Backbone keys not found in checkpoint: ['layer2.0.downsample.0.weight', 'layer2.0.downsample.1.weight', 'layer2.0.downsample.1.bias', 'layer2.0.downsample.1.running_mean', 'layer2.0.downsample.1.running_var', 'layer3.0.downsample.0.weight', 'layer3.0.downsample.1.weight', 'layer3.0.downsample.1.bias', 'layer3.0.downsample.1.running_mean', 'layer3.0.downsample.1.running_var', 'layer4.0.downsample.0.weight', 'layer4.0.downsample.1.weight', 'layer4.0.downsample.1.bias', 'layer4.0.downsample.1.running_mean', 'layer4.0.downsample.1.running_var']
19:31:18 [INFO]   Training: Model B — ResNet-18 3D (MedicalNet pretrained)
19:31:18 [INFO]   Parameters: 33,162,052 total, 33,162,052 trainable
19:31:18 [INFO] Backbone frozen — training FC head only.
19:31:18 [INFO] 
── B: Phase 1 — head-only (10 epochs) ──
19:31:33 [INFO]   [  1/10] train  loss 1.3781  acc 0.5000 │ val  loss 1.3775  acc 0.6182 │ 15.2s                                                              
19:31:48 [INFO]   [  2/10] train  loss 1.3357  acc 0.5551 │ val  loss 1.3389  acc 0.5697 │ 15.2s                                                              
19:32:03 [INFO]   [  3/10] train  loss 1.3760  acc 0.5077 │ val  loss 1.3863  acc 0.5939 │ 15.0s                                                              
19:32:18 [INFO]   [  4/10] train  loss 1.3603  acc 0.5256 │ val  loss 1.3331  acc 0.5758 │ 15.2s                                                              
19:32:33 [INFO]   [  5/10] train  loss 1.3651  acc 0.5308 │ val  loss 1.3102  acc 0.5636 │ 15.0s                                                              
19:32:48 [INFO]   [  6/10] train  loss 1.3814  acc 0.5128 │ val  loss 1.3484  acc 0.5273 │ 15.2s                                                              
19:33:03 [INFO]   [  7/10] train  loss 1.3380  acc 0.4974 │ val  loss 1.4244  acc 0.5818 │ 14.9s                                                              
19:33:18 [INFO]   [  8/10] train  loss 1.3913  acc 0.5000 │ val  loss 1.4374  acc 0.6182 │ 15.0s                                                              
19:33:33 [INFO]   [  9/10] train  loss 1.3647  acc 0.5782 │ val  loss 1.3516  acc 0.5394 │ 15.1s                                                              
19:33:48 [INFO]   [ 10/10] train  loss 1.3512  acc 0.5038 │ val  loss 1.3222  acc 0.5879 │ 14.9s                                                              
19:33:48 [INFO] All layers unfrozen — full fine-tuning.
19:33:48 [INFO] 
── B: Phase 2 — full fine-tune ──
19:34:06 [INFO]   [  1/90] train  loss 1.3395  acc 0.5115 │ val  loss 1.4162  acc 0.5758 │ 17.9s                                                              
19:34:24 [INFO]   [  2/90] train  loss 1.3429  acc 0.5141 │ val  loss 1.3487  acc 0.5455 │ 17.8s                                                              
19:34:42 [INFO]   [  3/90] train  loss 1.3268  acc 0.5333 │ val  loss 1.3554  acc 0.5576 │ 17.9s                                                              
19:35:00 [INFO]   [  4/90] train  loss 1.3061  acc 0.5474 │ val  loss 1.3975  acc 0.5515 │ 17.9s                                                              
19:35:18 [INFO]   [  5/90] train  loss 1.3507  acc 0.5462 │ val  loss 1.4120  acc 0.6061 │ 17.7s                                                              
19:35:35 [INFO]   [  6/90] train  loss 1.3416  acc 0.5359 │ val  loss 1.4036  acc 0.6182 │ 17.6s                                                              
19:35:53 [INFO]   [  7/90] train  loss 1.3542  acc 0.5462 │ val  loss 1.4030  acc 0.6182 │ 17.8s                                                              
19:36:11 [INFO]   [  8/90] train  loss 1.3509  acc 0.5474 │ val  loss 1.3773  acc 0.6182 │ 17.8s                                                              
19:36:29 [INFO]   [  9/90] train  loss 1.3494  acc 0.5359 │ val  loss 1.3976  acc 0.6121 │ 17.8s                                                              
19:36:46 [INFO]   [ 10/90] train  loss 1.3467  acc 0.5295 │ val  loss 1.3586  acc 0.6182 │ 17.8s                                                              
19:37:04 [INFO]   [ 11/90] train  loss 1.3284  acc 0.5462 │ val  loss 1.3962  acc 0.6061 │ 17.8s                                                              
19:37:22 [INFO]   [ 12/90] train  loss 1.3338  acc 0.5462 │ val  loss 1.3230  acc 0.6182 │ 17.9s                                                              
19:37:40 [INFO]   [ 13/90] train  loss 1.3415  acc 0.5308 │ val  loss 1.3619  acc 0.6182 │ 17.8s                                                              
19:37:58 [INFO]   [ 14/90] train  loss 1.3306  acc 0.5385 │ val  loss 1.3948  acc 0.6182 │ 17.8s                                                              
19:38:16 [INFO]   [ 15/90] train  loss 1.3232  acc 0.5615 │ val  loss 1.3507  acc 0.6182 │ 17.9s                                                              
19:38:34 [INFO]   [ 16/90] train  loss 1.3049  acc 0.5449 │ val  loss 1.3710  acc 0.6182 │ 17.9s                                                              
19:38:34 [INFO]   Early stopping at epoch 16.
19:38:34 [INFO]   Best val accuracy: 0.6182  (checkpoint: results\B\best_model.pt)
19:38:34 [INFO]   Evaluating on test set …
19:38:37 [INFO]   Test → accuracy: 0.6182, macro F1: 0.1910
19:38:37 [INFO] Saved metrics → results\B\metrics.json
19:38:37 [INFO] Saved confusion matrix → results\B\confusion_matrix.png
19:38:37 [INFO] Saved training curve → results\B\training_curve.png

────────────────────────────────────────────────────────────────────────────────────────────
  RESULTS COMPARISON
────────────────────────────────────────────────────────────────────────────────────────────
  Model                                            Accuracy   Macro P   Macro R   Macro F1
────────────────────────────────────────────────────────────────────────────────────────────
  Model A — Custom CNN (scratch)                   0.6242     0.2959    0.2731    0.2431  
  Model A′ — ResNet-18 3D (scratch)                0.6182     0.1545    0.2500    0.1910  
  Model B — ResNet-18 3D (MedicalNet pretrained)   0.6182     0.1545    0.2500    0.1910  
────────────────────────────────────────────────────────────────────────────────────────────
  Majority-class baseline (always 'Mild'): ~0.6160
────────────────────────────────────────────────────────────────────────────────────────────

19:38:37 [INFO] Combined results → results\combined_results.json
19:38:37 [INFO] Done.