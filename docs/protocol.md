# Training and evaluation protocol

Formal mode uses 3,000 epochs, seed 100, batch 4, and deterministic paired 256×256 GoPro crops. The final batch contains three samples. Each epoch uses 526 committed updates. Adam starts at 0.0001 and StepLR halves the rate after each 500 completed epochs. The final stage is supervised by mean RGB L1 plus 0.1 times the mean complex FFT difference modulus with an unnormalized forward FFT. The no-FFT control omits that term.

In formal mode, evaluate all 1,111 GoPro test images every 200 epochs through epoch 3,000. Inference runs at native resolution, with right/bottom reflection padding to a multiple of four, followed by cropping and clipping. Compute PSNR, SSIM3D, PIQ 0.8.0 MS-SSIM, VIF and MSE per image. Arithmetic mean across images is the dataset score. Pick the largest unrounded PSNR among valid complete evaluations, with later epoch as tie-breaker.

Evaluate 2,025 HIDE test pairs once for the formal baseline using the GoPro-selected checkpoint. The formal criteria require 15 valid GoPro evaluations, and the baseline additionally needs a valid HIDE evaluation. Invalid measurements are retained with their status and excluded from selection.
