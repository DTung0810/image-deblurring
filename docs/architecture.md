# DiCoNAT architecture

Two independent restoration stages share topology. Within a stage, the native image and its exact 90° counterclockwise rotation call the same encoder and decoder. Inverse-rotate the companion bottleneck, add it to the native bottleneck, and decode each orientation with its corresponding skips. Decoder outputs are residual RGB images. The stage returns the left-associated sum of its input, native residual and inverse-aligned companion residual. The second stage receives the first stage's unclipped output.

| Resolution | Width | Encoder blocks | Decoder blocks | Heads | Dilated spacing |
|---|---:|---:|---:|---:|---:|
| Full | 32 | 6 | 4 | 2 | 36 |
| Half | 64 | 6 | 6 | 4 | 18 |
| Quarter | 128 | 6 | 8 | 8 | 9 |

The stem and downsampling convolutions have ReLU. ResBlock uses two 3×3 convolutions with ReLU between them. The decoder expands resolution with transposed convolution, concatenates the matching branch skip, and uses linear 1×1 projection. DiNAT alternates local and dilated attention, with channel-wise LayerNorm at each pixel and trainable RPB. The channel gate modulates attention before its first residual sum. The second residual sum uses DMFN. See §A.4 for same-residue boundary windows and padding before QKV.

Baseline and attention swap have 7,508,210 trainable parameters. One stage has 3,754,105. `inspect-model` checks trace shapes, layer parameter counts, intra-stage reuse, and independence between stages. The expected architecture counts are derived from §A of the specification.
