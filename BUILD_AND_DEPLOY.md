# Native Windows Build, Launch, Promotion, and Rollback Guide

This guide documents how to compile the native Windows `sm_89` binary, launch the verified `lysios-131072-fp8-r13` configuration with placeholder paths, verify that the running process loaded the calibrated burst-gated `B=16` policy, and switch reversibly with instant rollback.

---

## 1. Prerequisites & Space-Free Build Environment (Windows x64 + RTX 4090)

- **GPU & Driver**: NVIDIA GeForce RTX 4090 (24 GB VRAM, Ada Lovelace `sm_89`) with a CUDA 12.8-capable Windows WDDM driver.
- **Host Compiler**: Visual Studio 2022 Build Tools (`Microsoft.VisualStudio.Workload.VCTools`, MSVC `19.44.35230` / toolset `14.44.35207`) + Ninja (`1.12+`) + CMake (`3.28+`).
- **CUDA Toolkit**: CUDA `12.8` (`nvcc 12.8.93`, `cudart`, `cublas`, `cublasLt`).

### Critical Windows `nvcc.exe` Rule: Space-Free `TEMP`, Source, and Build Directories
If the Windows user profile path contains spaces, `nvcc.exe` can fail silently with exit code `2` during CMake compiler identification because internal host-compiler temporary response files break on unquoted spaces in `TEMP`/`TMP`. Always stage the source tree, build tree, and `TEMP`/`TMP` on space-free paths (for example `C:\build-work\seppia-src`, `C:\build-work\seppia-build`, and `C:\Windows\Temp`).

```bat
@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set "TEMP=C:\Windows\Temp"
set "TMP=C:\Windows\Temp"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_PATH%\bin;%PATH%"

cmake -S C:\build-work\seppia-r13-src -B C:\build-work\seppia-r13-build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=89 ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe"
if errorlevel 1 exit /b 1

cmake --build C:\build-work\seppia-r13-build --target seppia test_stage6_lmhead_overlap test_stage7_m16_exact --parallel 16
if errorlevel 1 exit /b 1
```

### Runtime DLL Staging
Place `seppia.exe` in a dedicated versioned directory alongside the prior release (never overwriting the rollback binary):

```text
<APP_ROOT>\
  models\
    lysios-ud-iq4-xs\
      Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf
      Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00002-of-00002.gguf
  drafter\
    dflash2\
      config.json
      model.safetensors
  adapters\
    loop-adapter\
      loop_adapter_mlx.safetensors
  backups\                             <-- Optional Scheduled Task rollback snapshot
    previous-task-action.json
  runtimes\
    seppia-v050-round12\bin\           <-- Kept intact for instant rollback (B=8 control)
      seppia.exe
      cudart64_12.dll
      cublas64_12.dll
      cublasLt64_12.dll
    seppia-v050-round13\bin\           <-- Parallel adaptive B=16 release directory
      seppia.exe
      cudart64_12.dll
      cublas64_12.dll
      cublasLt64_12.dll
```

### Native Windows L0 Gate Verification (Run Before Any Promotion)
When the GPU is idle/released from production, run both native L0 binaries and require `exit_code == 0` and zero bit/ID mismatches:

```powershell
C:\build-work\seppia-r13-build\test_stage6_lmhead_overlap.exe
C:\build-work\seppia-r13-build\test_stage7_m16_exact.exe
```

---

## 2. Deployed Launch Configuration (`lysios-131072-fp8-r13`)

Replace `<APP_ROOT>` with your local installation directory (for example `C:\llm-runtime`).

### Direct Foreground Launch (No Scheduled Task Required)
To run the server directly in a PowerShell terminal without configuring a Windows Scheduled Task, set the `$env:SEPPIA_*` environment variables below (replacing `<APP_ROOT>` in `$env:SEPPIA_LOOP_ADAPTER`) and invoke `seppia.exe serve` in the same session:

```powershell
$appRoot = "C:\llm-runtime"
# First export the $env:SEPPIA_* variables listed below, then start the server:
& "$appRoot\runtimes\seppia-v050-round13\bin\seppia.exe" serve `
  "$appRoot\models\lysios-ud-iq4-xs\Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf" `
  --embed-host --ctx 131072 --quant kv=fp8,draft=int8 --host 127.0.0.1 --port 8080 `
  --model-id qwen4-35b-a3b --temperature 1 --top-p 0.95 --top-k 20 `
  --drafter dflash2 --drafter-path "$appRoot\drafter\dflash2"
```

### Command-Line Arguments
```text
"<APP_ROOT>\runtimes\seppia-v050-round13\bin\seppia.exe" serve ^
  "<APP_ROOT>\models\lysios-ud-iq4-xs\Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf" ^
  --embed-host ^
  --ctx 131072 ^
  --quant kv=fp8,draft=int8 ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --model-id qwen4-35b-a3b ^
  --temperature 1 ^
  --top-p 0.95 ^
  --top-k 20 ^
  --drafter dflash2 ^
  --drafter-path "<APP_ROOT>\drafter\dflash2"
```

### Environment Variables (`lysios-131072-fp8-r13`)
```powershell
# Recurrent-depth loop adapter & loop-breaker defaults
$env:SEPPIA_LOOP_ADAPTER        = "<APP_ROOT>\adapters\loop-adapter\loop_adapter_mlx.safetensors"
$env:SEPPIA_LOOP_DEPTH          = "1"
$env:SEPPIA_LOOP_HIGH_DEPTH     = "1"
$env:SEPPIA_LOOP_AUTO_EFFORT    = "1"
$env:SEPPIA_DEFAULT_LOOP_BREAK  = "1"
$env:SEPPIA_VERIFY_THRESHOLD    = "0.25"

# Width-invariant 0-ULP exactness + Tensor-Core B=16 drafter + async overlap
$env:SEPPIA_EXACT_WIDE          = "1"
$env:SEPPIA_FAST_EXACT_DOWN     = "1"
$env:SEPPIA_FAST_EXACT_LMHEAD   = "1"
$env:SEPPIA_FAST_EXACT_DENSE    = "1"
$env:SEPPIA_OVERLAP_RB          = "1"
$env:SEPPIA_HIST_BYPASS         = "1"
$env:SEPPIA_HIST_MIN_PROMPT     = "12"
$env:SEPPIA_HIST_MIN_GEN        = "16"
$env:SEPPIA_HIST_MAX_K          = "15"
$env:SEPPIA_DFLASH_TC           = "1"
$env:SEPPIA_DFLASH_BLOCK_SIZE   = "16"

# Burst-gated B=16 + bucketed sparse CUDA-graph ladder + calibrated 16-slot Dinkelbach
$env:SEPPIA_DFLASH_ADAPTIVE_B16 = "3"
$env:SEPPIA_SPARSE_WIDTHS       = "1"
$env:SEPPIA_VERIFY_MODE         = "hybridspec"
$env:SEPPIA_AV_MIN_K            = "1"
$env:SEPPIA_AV_ONLINE_COST      = "0"
$env:SEPPIA_AV_LR               = "0.04"
$env:SEPPIA_AV_INIT_W           = "0.8966"
$env:SEPPIA_AV_B_SLOTS          = "-0.4101,-0.3783,-0.4329,-0.7612,-0.5090,-0.1865,-0.1642,-0.1822,-0.0015,-0.2844,-0.4193,0.0105,-0.1178,-0.0083,-0.2026,-0.2026"
$env:SEPPIA_AV_COSTS            = "5.9674,5.9139,6.4842,6.9077,7.4588,8.0602,8.5656,9.0406,9.8432,10.6458,11.4484,12.2510,12.7913,13.3316,13.8719,14.4122;6.5722,6.5843,7.1068,7.4573,8.2410,8.8410,9.6760,10.2470,10.8873,11.5276,12.1679,12.8082,13.4076,14.0069,14.6062,15.2056;6.5722,6.5843,7.1068,7.4573,8.2410,8.8410,9.6760,10.2470,10.8873,11.5276,12.1679,12.8082,13.4076,14.0069,14.6062,15.2056;6.5722,6.5843,7.1068,7.4573,8.2410,8.8410,9.6760,10.2470,10.8873,11.5276,12.1679,12.8082,13.4076,14.0069,14.6062,15.2056"
```

---

## 3. Optional: Windows Scheduled Task Switching, Post-Cutover Verification, and Instant Rollback

See [`scripts/promote_profile_template.ps1`](scripts/promote_profile_template.ps1) for a standalone, zero-PII Scheduled Task switcher implementing these safeguards:

1. **Mutex & Authoritative `/v1/stats.queue` Gate**:
   - Acquires a named transition mutex so concurrent trials or promotions cannot collide.
   - Queries `http://127.0.0.1:8080/v1/stats` and requires `queue.running == false` and `queue.waiting == 0` (plus `/health` idle) *immediately before* stopping the active task.
2. **Post-Stop Environment Mutation Inside Rollback `try / catch`**:
   - Writes `[User]` `SEPPIA_*` environment variables *only after* the active server has stopped cleanly, inside a `try / catch` block that snapshots and restores the exact prior `[User]` environment and Scheduled Task action automatically if `/v1/models` fails to advertise `qwen4-35b-a3b` with `max_model_len == 131072` within 55 seconds.
3. **Post-Promotion Endpoint Verification & Optional Wide-Speculation Telemetry**:
   - Run [`scripts/verify_endpoint.py`](scripts/verify_endpoint.py) immediately after promotion to verify `/health`, `max_model_len == 131072`, `/v1/stats.queue` idleness, deterministic `T=0` repeat parity, and stochastic fallback:
     ```powershell
     python .\scripts\verify_endpoint.py --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b --expected-ctx 131072
     ```
   - Add `--verify-wide-spec` for optional observational Seppia `/v1/stats` telemetry on a synthetic 12K-token retrieval prompt. It requires well-formed `/v1/stats` records, an idle queue, and the expected retrieval output, and records `last_request.spec_tokens_per_round` (`tau`): `tau > 8.0` provides behavioral evidence of wider (`B > 8`) speculation on that request, whereas `tau <= 8.0` is reported as inconclusive for profile identity rather than a release failure (since whole-request average `tau` depends on prompt and reasoning acceptance). Verify exact profile identity via the Scheduled Task binary SHA-256 and configured `[User]` `SEPPIA_*` environment variables.
4. **One-Command Reversible Rollback (`lysios-131072-fp8-r12`)**:
   - Switch cleanly back to the preserved `B=8` rollback binary and clear all adaptive `B=16` `[User]` environment variables:
     ```powershell
     $env:LYSIOS_APP_ROOT = "<APP_ROOT>"
     powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\promote_profile_template.ps1 -Profile lysios-131072-fp8-r12
     ```
