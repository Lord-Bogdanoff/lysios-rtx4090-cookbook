# Lysios release provenance

The measured configuration uses one RTX 4090 with 24 GB of VRAM, a native Windows `sm_89` build of Seppia, the two-shard Lysios `UD-IQ4_XS` checkpoint, a 131,072-token FP8 KV cache, and speculative decoding with DFlash2. The recurrent-depth results also use the legacy Looped Qwen4 three-pass adapter below. Keep those inputs fixed when comparing engines or decoding policies.

| Component | Reproduction pin |
| --- | --- |
| Qwen base | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Lysios source checkpoint | [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), revision `e933657bd3d583d63f6f45333f68a47b7f87408f` |
| Runtime GGUF | [PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF](https://huggingface.co/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF), revision `acde1b84d9f59c85ab58fb7b6413633a23a6b685`, both `UD-IQ4_XS` shards. Keep them together and pass the first shard to the loader. |
| Draft weights | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Recurrent-depth adapter | [Jason Titus's Looped Qwen4](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), revision `032eebcaa3edc5525f0612a83f878a36c34eea07`, file `mlx/default_t3/loop_adapter_mlx.safetensors` (`mlx_serve_looped_qwen4_exp_v1`). Published SHA-256 `524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a`. [Pinned file listing](https://huggingface.co/api/models/sliderforthewin/Looped-Qwen4-35B-A3B/tree/032eebcaa3edc5525f0612a83f878a36c34eea07/mlx/default_t3) |
| Engine baseline | [Seppia v0.5.0](https://github.com/sfumato-ai/seppia/commit/2148a15002255eb58bd53e8c94fce6c7acf689c2), commit `2148a15002255eb58bd53e8c94fce6c7acf689c2`, plus the candidate-specific changes documented in the recipe. |

Check the downloaded files against their published SHA-256 values.

| Input | SHA-256 |
| --- | --- |
| Lysios GGUF shard 1 | `eb26c602aeb8bc88f0092f5409366cf023492c4c7db3ed98fcd81e1ad8ce26d4` |
| Lysios GGUF shard 2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| DFlash2 `model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| Looped Qwen4 `loop_adapter_mlx.safetensors` | `524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a` |

[Pinned GGUF file records](https://huggingface.co/api/models/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF/tree/acde1b84d9f59c85ab58fb7b6413633a23a6b685/UD-IQ4_XS) · [Pinned DFlash2 file records](https://huggingface.co/api/models/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

The checkpoint, quantization, and DFlash2 repositories identify their assets as Apache-2.0. The Looped Qwen4 repository identifies its adapter as MIT. The legacy adapter pin is intentional. The newer v2.2 release has different weights and would require a separate evaluation. Attribute the Ada warp-bitonic sampler work to [qwengine](https://github.com/satellitedown/qwengine) where applicable and preserve its Apache-2.0 license and notices with any redistributed adaptation. [Lysios checkpoint](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) · [GGUF preparation](https://huggingface.co/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF) · [DFlash2 license](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/LICENSE) · [Adapter license and revisions](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)

The pinned Seppia tree has no top-level license file. Seppia added Business Source License 1.1 in a later commit. Its terms apply per version, and the rights for redistributing the exact historical derivative remain unverified. Obtain the applicable permission before distributing a patch containing upstream code or an engine binary from the historical tree. Original cookbook material, upstream source, and model weights each retain their own terms. [Pinned source tree](https://api.github.com/repos/sfumato-ai/seppia/git/trees/2148a15002255eb58bd53e8c94fce6c7acf689c2) · [Seppia license addition](https://github.com/sfumato-ai/seppia/commit/e690859e44227ba0a83a1808956bc761df1b9ab5) · [Current Seppia license](https://raw.githubusercontent.com/sfumato-ai/seppia/main/LICENSE)

The public pins reproduce the upstream inputs and support rerunning the documented comparisons with applicable engine source. Exact reconstruction of the deployed binary also requires the candidate source changes, compiler and build settings, and any runtime-converted assets identified in the release ledger. A binary digest is evidence of identity, but cannot reconstruct a binary. Use the verified deployment ledger for the candidate and control binary SHA-256, patch or source-tree digests, converted-asset hashes where applicable, effective runtime flags, and result checksums. A missing digest or disputed source grant leaves that part of the build unreproduced.

## Verified Native Windows Release Digests & Toolchain

The deployed release (`lysios-131072-fp8-r13`, arm `s8c_win_b16_stock_cal`) uses **100% public stock DFlash2 weights** (`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) with zero private drafter checkpoints. Only the experimental comparison arm `s7_win_b16_train_ad` in the ablation table used a private locally distilled DFlash2 checkpoint (`B16_run1-best`), which is neither deployed nor redistributed.

Because the historical Seppia base commit (`2148a15002255eb58bd53e8c94fce6c7acf689c2`) has unverified redistribution rights, source diffs touching upstream Seppia files are excluded from this public cookbook for licensing reasons. The patch SHA-256 (`seppia_r12_to_r13_win_sm89.patch`) and compiled Windows `sm_89` artifact digests are recorded below solely as release-verification digests; readers with licensed Seppia access can re-implement the changes from [`IMPLEMENTATION.md`](IMPLEMENTATION.md).

| Build / Evidence Artifact | Toolchain / Role | SHA-256 |
| --- | --- | --- |
| `B=8` Control `seppia.exe` (Windows x64 `sm_89`) | Prior live baseline & rollback binary (`229,637,120` B) | `4ae460fff11ffb8573dac4d79d0ea89f4bd2f10b4322b5fbd6f09171f7980dbd` |
| Adaptive `B=16` Release `seppia.exe` (Windows x64 `sm_89`) | Deployed `lysios-131072-fp8-r13` binary (MSVC `19.44.35230`, `nvcc 12.8.93`, `CMAKE_CUDA_ARCHITECTURES=89`, Ninja Release) | `34059ee451ef137d1bee191b365085d646cb7925090e48b91edcbf467a8fd8aa` |
| `test_stage6_lmhead_overlap.exe` (Windows x64 `sm_89`) | Native L0 `Q6_K`/`Q5_K` `0`-ULP exactness & latency gate | `598a72ed726f06aa0b341df6aed328e3b34d252dee93d6dabfce79b3076234e7` |
| `test_stage7_m16_exact.exe` (Windows x64 `sm_89`) | Native L0 `M=9..16` INT8 MMA & `Q6_K` 65K top-1 exactness gate | `f1fd694a0fbafe0266318167349ebcfc69c087606dce837702168a48cf4db92b` |
| `seppia_r12_to_r13_win_sm89.patch` (verification digest only) | Unified diff from `B=8` control source to adaptive `B=16` release (`236,798` B; **excluded from public repo for licensing reasons**) | `9dd9f6b1ec8b078c1591352164f850d1941246bd66f4c766f68e53685c2bd27d` |
