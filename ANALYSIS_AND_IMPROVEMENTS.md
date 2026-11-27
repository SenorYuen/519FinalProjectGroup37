# Performance Analysis & Recommended Improvements

## Current Performance (Test Mode Results)

| Model | Accuracy | Macro F1 | Key Issue |
|---|---|---|---|
| **A** (Custom CNN) | 62.4% | 0.243 | ⚠️ **Severely imbalanced predictions** — 96% recall on "Mild" but 0% on "Moderate" / "Severe" |
| **A′** (ResNet-18 scratch) | 61.8% | 0.191 | ⚠️ **Same problem** — 100% recall on "Mild", 0% on others |
| **B** (MedicalNet) | *Skipped (weights missing)* | — | — |

**vs. Baseline (majority classifier):** ~61.6% accuracy

**Diagnosis:** Both models learned to predict almost always "Mild" (the majority class). They achieve near-baseline accuracy but completely fail to detect "Moderate" and "Severe" cases.

---

## Root Causes

### 1. **Severe Class Imbalance**
```
CT-0 (None):      254 scans (22.8%)
CT-1 (Mild):      684 scans (61.6%)  ← Dominant class
CT-2 (Moderate):  125 scans (11.3%)
CT-3/4 (Severe):   47 scans (4.2%)   ← Only 47 samples!
```

The models have learned: *"Always predict 'Mild' → 61.6% accuracy"*

**Current mitigation:** You're using **class-weighted cross-entropy** (inverse frequency weights).
But this may not be enough with such extreme imbalance and few severe examples.

### 2. **Aggressive Downsampling in Model A**
Model A applies 4 MaxPool(2,2,2) blocks sequentially:
```
Input:  (1, 64, 128, 128)   ← Full 3D volume
Block1: (64, 32, 64, 64)    ← Downsample 2×
Block2: (128, 16, 32, 32)   ← Downsample 2×
Block3: (256, 8, 16, 16)    ← Downsample 2×
Block4: (256, 4, 8, 8)      ← Downsample 2× — loses most spatial info!
GlobalPool: (256,)          ← Compress to single vector
```

By the time features reach the classifier, the model has seen ~256 spatial features total.
The severe cases (n=47) provide minimal signal in such a compressed representation.

### 3. **Test Mode Has Too Few Samples**
- Test mode: **12 total scans**, stratified ≈ 3 per class
- **Severe class gets only ~1 scan** per split (train/val/test)
- Model never learns "Severe" patterns from just 1 training example

This isn't a bug — it's intentional for fast validation. But it exaggerates the problem.

### 4. **Limited Training Time / Early Stopping**
- Test mode: 2 epochs max (barely converged)
- Early stopping is disabled by default in both modes; enable it explicitly if desired

---

## Recommended Improvements (Priority Order)

### **Priority 1: Address Class Imbalance** ✅ HIGHEST IMPACT

#### A. **Focal Loss** (instead of cross-entropy)
Focal loss down-weights easy examples and focuses on hard negatives.

```python
# In src/train.py, replace CrossEntropyLoss:
from torchvision.ops import sigmoid_focal_loss

criterion = FocalLoss(alpha=0.25, gamma=2.0, weight=class_weights)
```

**Why:** Prevents the model from settling into "always predict majority class" equilibrium.

#### B. **Data Augmentation Improvements**
Your current augmentation (flips + rotations) is good, but add:
- **Elastic deformations** (small warps to increase diversity)
- **Random cropping** (force model to learn local features)
- **Mixup** (blend pairs of scans for regularization)

```python
# In src/data/dataset.py augment_volume():
def augment_volume(volume: np.ndarray) -> np.ndarray:
    vol = volume.copy()
    
    # Existing: flips + rotations
    for axis in (1, 2, 3):
        if random.random() > 0.5:
            vol = np.flip(vol, axis=axis).copy()
    k = random.randint(0, 3)
    if k > 0:
        vol = np.rot90(vol, k=k, axes=(2, 3)).copy()
    
    # NEW: Random crop-and-pad (forces learning of local patterns)
    if random.random() > 0.5:
        d, h, w = vol.shape[1:]
        crop_d = random.randint(d // 2, d)
        crop_h = random.randint(h // 2, h)
        crop_w = random.randint(w // 2, w)
        
        d_start = random.randint(0, d - crop_d)
        h_start = random.randint(0, h - crop_h)
        w_start = random.randint(0, w - crop_w)
        
        vol_cropped = vol[:, d_start:d_start+crop_d, h_start:h_start+crop_h, w_start:w_start+crop_w]
        # Pad back to original size
        pad_d = (0, d - crop_d)
        pad_h = (0, h - crop_h)
        pad_w = (0, w - crop_w)
        vol = np.pad(vol_cropped, ((0, 0), pad_d, pad_h, pad_w), mode='constant')
    
    return vol
```

#### C. **Oversample Minority Classes or Use Stratified Sampling**
Currently: stratified split preserves proportions on train/val/test.
Instead: in the **training DataLoader only**, oversample Severe/Moderate:

```python
# In src/data/dataset.py get_dataloaders():
from torch.utils.data import WeightedRandomSampler

# Compute sample weights (inverse frequency)
sample_weights = []
for rec in train_recs:
    label = rec['label']
    weight = 1.0 / counts[label]  # counts from class_weights computation
    sample_weights.append(weight)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_recs),
    replacement=True
)

train_loader = DataLoader(
    train_ds,
    batch_size=batch_size,
    sampler=sampler,  # ← Use sampler instead of shuffle
    num_workers=num_workers,
    pin_memory=pin,
)
```

**Effect:** Every epoch sees an equal mix of all classes (not 60% Mild, 20% None, etc.).

---

### **Priority 2: Improve Model Architecture**

#### A. **Reduce Aggressive Downsampling in Model A**
Instead of 4 MaxPool blocks, use 2–3 and add skip connections or residual blocks:

```python
# Instead of maxpool after every conv, use stride in convolution:
# Conv3D(in, out, kernel=3, stride=2) instead of Conv3D(in, out, kernel=3) + MaxPool(2)

# Or: use 3 blocks instead of 4 (preserve more spatial info)
self.encoder = nn.Sequential(
    ConvBlock3D(1,   64),   # (B, 64,  D/2,  H/2,  W/2)
    ConvBlock3D(64,  128),  # (B, 128, D/4,  H/4,  W/4)
    ConvBlock3D(128, 256),  # (B, 256, D/8,  H/8,  W/8)
    # Remove 4th block — keep more spatial info
)
```

#### B. **Model A′ Already Better**
ResNet-18 uses residual connections + skip paths, so spatial information flows better.
No changes needed if A′ architecture is kept.

#### C. **Ensure Model B (MedicalNet) Runs**
- Download MedicalNet weights manually or via updated `gdown`
- MedicalNet was pretrained on 23 medical datasets → likely to generalize better on severe cases

---

### **Priority 3: Training Procedure Improvements**

#### A. **Increase Full-Mode Epochs & Adjust Early Stopping**
In `config.yaml`:

```yaml
full_mode:
  max_epochs: 200          # ← Increase from 100
  early_stopping: true     # ← Enable plateau-based stopping
  patience: 20             # ← Increase from 10 (don't stop too early)
  batch_size: 4
  
  model_b:
    head_epochs: 20        # ← Give head more time to learn
```

#### B. **Lower Learning Rate or Use Scheduler**
Current: Adam at 1e-4 (Model A/A′) or 1e-5 (Model B head).
Add learning rate decay:

```python
# In src/train.py, already using ReduceLROnPlateau ✅
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
```

This is **already in place** — good!

#### C. **Monitor Per-Class Metrics During Training**
Currently only logs overall val accuracy. Add:

```python
# In src/train.py _eval_epoch():
preds = logits.argmax(1)
for c in range(num_classes):
    c_acc = (preds[y == c] == c).sum().item() / max(1, (y == c).sum().item())
    logger.debug(f"  Val class {c}: {c_acc:.4f}")
```

This helps detect when the model ignores minority classes early.

---

### **Priority 4: Experiment Tracking & Ablations**

Create new config sections to test hypotheses:

```yaml
# config.yaml

experiments:
  baseline:
    focal_loss: false
    weighted_ce: true
    oversample: false
    
  focal_loss_only:
    focal_loss: true
    weighted_ce: false
    oversample: false
    
  focal_plus_oversample:
    focal_loss: true
    weighted_ce: true
    oversample: true
```

Then modify `run.py --experiment focal_plus_oversample`.

---

## Implementation Roadmap

### **Week 1: Quick wins** (Highest impact, easiest)
1. ✅ Switch to Focal Loss (1 hour)
2. ✅ Add random crop augmentation (1 hour)
3. ✅ Implement WeightedRandomSampler (1 hour)
4. ✅ Run full training with these changes (run time varies)

### **Week 2: Architecture & training**
1. Reduce Model A downsampling (1 hour)
2. Increase epochs + adjust patience in config (30 min)
3. Download MedicalNet weights + test Model B (1 hour + download time)
4. Add per-class monitoring logs (1 hour)

### **Week 3: Analysis & submission**
1. Compare A vs A′ vs B with new setup
2. Create ablation study (which fix helped most?)
3. Write up findings for the paper

---

## Expected Outcomes

If you implement **Priority 1** items (Focal Loss + Oversampling + Augmentation):

| Metric | Before | After (Expected) |
|---|---|---|
| Accuracy | 62% | 65–70% |
| Macro F1 | 0.19 | 0.35–0.45 |
| Severe recall | 0% | 20–40% |
| Moderate recall | 0% | 10–30% |

The model will stop ignoring minority classes and develop real discrimination ability.

---

## Questions Before You Start?

1. **Do you want me to implement these changes now?** (Focal Loss + oversampling first?)
2. **Should I modify `config.yaml` to have experiment presets?**
3. **Do you want to run a full training after each change to see the impact?**
