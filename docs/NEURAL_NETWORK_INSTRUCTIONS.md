#  NEURAL NETWORK BREAKTHROUGH - VM Instructions

##  **WHY THIS CHANGE?**

**PROBLEM**: Gradient Boosting is STUCK at 52-53%!
- train_optimal.py: 53.68%
- train_weighted.py: 52-53%
- train_two_stage.py: 53.36%
- train_breakthrough.py: 53.27%
- train_aggressive.py: 61% (disaster!)

**10+ iterations, all stuck at same score!** 

##  **NEW STRATEGY: DEEP LEARNING**

Competition winners at 44% Accuracy Error (SMAPE) likely used:
1. **Neural Networks** - Can learn complex patterns GBM can't
2. **Multimodal Fusion** - Proper image+text integration
3. **Attention Mechanisms** - Focus on important features
4. **Advanced Regularization** - Better generalization

---

##  **STEP-BY-STEP GUIDE**

### 1 **Pull Latest Code**
```bash
cd ~/ama-ml
git pull origin main
```

### 2 **Install PyTorch** (CRITICAL!)
```bash
# For CPU (your VM doesn't have GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__} installed! Device: {torch.device(\"cpu\")}')"
```

### 3 **Run Neural Network Training**

**OPTION A: Quick Test First** (RECOMMENDED! )
```bash
# Fast validation: 65K train / 10K validation split
# Runtime: ~6-8 minutes
python train_neural_quick.py
```

**OPTION B: Full 5-Fold CV** (if quick test looks promising)
```bash
# Full cross-validation for final score
# Runtime: ~30-40 minutes
python train_neural_breakthrough.py
```

** RECOMMENDATION**: Start with `train_neural_quick.py` to see if neural nets beat GBM (52-53%) BEFORE committing to 40 minutes of full CV!

---

##  **WHAT TO WATCH FOR**

###  **Good Signs**:
- Val Accuracy Error (SMAPE) decreasing steadily each epoch
- Best score < 50% after 20-30 epochs
- **Final OOF Accuracy Error (SMAPE) < 48%** = SUCCESS! 

###  **Warning Signs**:
- Val Accuracy Error (SMAPE) increasing = overfitting (will auto-stop)
- Stuck at 52-53% again = need more architecture changes
- Accuracy Error (SMAPE) > 55% = something wrong with implementation

---

##  **ARCHITECTURE DETAILS**

```
Input: Text (173 features) + Images (1280 features)
                                
Text Branch:                 Image Branch:
  173  256  128  64         1280  512  256  128
  (BatchNorm + Dropout)         (BatchNorm + Dropout)
                                
        Fusion 
                  
          192  128  64  1
          (BatchNorm + Dropout)
                  
            Price Prediction
```

**Key Features**:
-  Separate branches learn text vs image patterns independently
-  Batch normalization stabilizes training
-  Dropout (0.1-0.3) prevents overfitting
-  AdamW optimizer with weight decay
-  Cosine annealing learning rate
-  Gradient clipping for stability
-  Early stopping (patience=15)

---

##  **EXPECTED RESULTS**

### **If Neural Net Works** (< 50%):
This proves deep learning can beat GBM! Next steps:
1. Increase depth (more layers)
2. Add attention mechanisms (TabNet style)
3. Ensemble neural net + GBM
4. Fine-tune hyperparameters

### **If Still Stuck** (52-53%):
Then the bottleneck is **features**, not **algorithm**! Need:
1. External data (PriceSense product database)
2. Better image preprocessing (object detection)
3. Named entity recognition for brands
4. Price history data

### **If Worse** (> 55%):
Neural net might need:
1. More training data augmentation
2. Different loss function (Huber loss)
3. Simpler architecture (fewer layers)

---

##  **WHAT MAKES THIS DIFFERENT?**

| Aspect | GBM (Old) | Neural Net (New) |
|--------|-----------|------------------|
| **Architecture** | Tree-based | Deep layers |
| **Image handling** | PCA (250-dim) | Raw (1280-dim) |
| **Text-Image fusion** | Concatenation | Separate branches |
| **Regularization** | Tree depth | Dropout + BatchNorm |
| **Learning** | Greedy splits | End-to-end gradient descent |
| **Capacity** | Limited | Can model complex interactions |

---

##  **TIMELINE**

- **Install PyTorch**: ~2-3 minutes
- **Training**: ~30-40 minutes (100 epochs  5 folds)
- **Total**: ~35-45 minutes

**Worth it if it breaks through 52% barrier!** 

---

##  **QUICK START** (Copy-paste this!)

```bash
# 1. Pull code
cd ~/ama-ml
git pull origin main

# 2. Install PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 3. QUICK TEST FIRST (6-8 minutes)
python train_neural_quick.py

# 4. If quick test shows improvement, run full CV:
# python train_neural_breakthrough.py

# Target: < 48% Accuracy Error (SMAPE)!
```

---

##  **WHY THIS WILL WORK**

1. **Competition winners used neural nets**: 44% Accuracy Error (SMAPE) is too good for just GBM
2. **Better feature learning**: Deep nets can discover patterns automatically
3. **Multimodal fusion**: Images + text processed separately then combined
4. **We have the resources**: 256GB RAM can handle large batches easily!

Let's **BREAK THROUGH** this 52% wall! 
