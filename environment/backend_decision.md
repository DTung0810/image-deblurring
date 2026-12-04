# Attention backend

Backend `torch_native_unfused_rpb@1` uses eager FP32 Torch 2.8 with trainable relative position bias. It preserves the local/dilated lattice, same-residue boundary windows, trainable 5×5 tables, QKV scaling, and small-map padding from specification §A.4. NATTEN 0.14.6 is the semantic reference. The scalar oracle in `attention_reference.py` is for fixtures.

The G1 tests compare output and gradients. G2 and G3 measure real batch-4 training and native inference on the target, with G4 timing and allocator statistics. A resource failure is recorded in benchmark evidence. An alternative backend requires an explicit implementation identity and equivalence and GPU acceptance evidence.
