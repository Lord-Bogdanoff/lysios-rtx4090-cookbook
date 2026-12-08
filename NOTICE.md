# Attribution & Upstream Licensing Notices

Original cookbook documentation, benchmark fixtures, helper scripts, and sanitized result ledgers in this repository are licensed under the MIT License (see [`LICENSE`](LICENSE)). Upstream model checkpoints, quantizations, adapters, samplers, and inference engine components retain their own separate license terms:

1. **Model Checkpoint, Quantization, and DFlash2 Drafter Weights (Apache-2.0)**:
   - `Qwen/Qwen4-35B-A3B`, `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`, `PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF`, and `RadixArk/Qwen4-35B-A3B-Dflash2` identify their assets as licensed under the Apache License, Version 2.0.
2. **Recurrent-Depth Adapter Weights (MIT)**:
   - `sliderforthewin/Looped-Qwen4-35B-A3B` (`mlx/default_t3/loop_adapter_mlx.safetensors`) identifies its adapter weights as licensed under the MIT License.
3. **Ada Warp-Bitonic Small-`top_k` Sampler Attribution (Apache-2.0)**:
   - Attribute the Ada warp-bitonic sampler work to [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) where applicable and preserve its Apache-2.0 license and notices with any redistributed adaptation.
4. **Seppia Inference Engine (Separate Upstream Terms — Not Included Here)**:
   - No Seppia source code, unified diffs containing upstream Seppia context lines, or compiled Seppia binaries are included in this repository. See [`PROVENANCE.md`](PROVENANCE.md) for commit pins and license history (`2148a15002255eb58bd53e8c94fce6c7acf689c2` vs. later BUSL-1.1 commits).
