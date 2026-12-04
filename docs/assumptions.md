# Reproduction decisions

The versioned decisions are included in each resolved recipe and copied to `assumptions.snapshot.json`.

| Decision | Implementation |
|---|---|
| A01 | Encoder widths and ResBlock counts follow the sources in §A.2. |
| A02 | Equation (19)–(22) order governs the attention/gate then DMFN sequence. Figure 2 depicts a different order. |
| A03 | Explicit channel LayerNorms, Conv1D gate and the pinned ResBlock/projection definitions. |
| A04 | Neighborhood and RPB indexing follow NATTEN 0.14.6, with local-first alternating blocks in an eager PyTorch implementation. |
| A05 | Transposed-convolution upsampling, linear skip/output projections, and the §A.5 sum order. |
| A06 | Deterministic paired random crop and FP32 RGB in [0,1] without additional augmentation. |
| A07 | The stored GoPro blur_gamma variant for both splits. |
| A08 | Complete stacks are exchanged at their existing resolution in the attention swap. |
| A09 | Pinned CPU construction/init order, numerical flags and platform evidence. |
| E01 | CPU FP64 for PSNR, MSE, SSIM3D and VIF and CPU FP32 for PIQ 0.8.0 MS-SSIM. |

The paper specifies the overall stage routing, decoder widths/counts/heads/dilations, the frequency objective and the reference training schedule. The remaining choices above are tracked as source-derived semantics, project decisions, assumptions or source conflicts, and are reported with measured comparisons.
