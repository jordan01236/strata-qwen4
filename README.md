# Strata + Qwen4-35B-A3B (community fork patch)

A patch for the [Strata](https://github.com/Niko1221/Strata) inference engine that runs Unsloth's
Qwen4-35B-A3B GGUFs with the model's own MTP draft head, plus the tuning that made it fast on AMD
RDNA3/RDNA4 cards. It is not an official Strata release.

## Speeds measured on my machines

Single user, OpenAI-compatible API, reasoning effort low, 900-token answers, plus one 38K-token prompt.

| Card | Quant | This fork: write / 38K read (tok/s) | llama.cpp + MTP | Official Strata Qwen4 |
|---|---|---|---|---|
| RX 7900 XT 20 GB (all experts in VRAM) | UD-IQ3_XXS | 140-176 / ~3,400 | 109-128 / ~1,250 | 88-91 / ~1,040 |
| RX 9070 XT 16 GB (half the experts in RAM) | UD-Q4_K_XL | 110-125 / ~4,400 | 51-54 / 380 (8K) | 28-36 / ~1,080 |
| RX 9070 XT 16 GB (2/3 of experts in RAM) | Q8_0 | 81-90 / ~4,400 | 40 / 201 (8K) | - |

The 9070 XT box has 64 GB DDR5; the 7900 XT box only has 16 GB, so it maps the experts instead of pinning them.

## What the patch changes

1. **Loads Qwen4 GGUFs.** Qwen4's architecture (`qwen4exp`) is Flash Next's with a smaller shape, so it uses
   Strata's `q4_lite` geometry. The GGUF reader hides the MTP block (layer 40), treats the fused `attn_qkv_gate`
   tensor as two row views, and counts tensors across both shards. The packer splits the fused
   hyper-connection and beta/alpha tensors. The tokenizer gets Qwen4's pre-tokenizer rule
   (checked token-for-token against llama.cpp).
2. **Uses Qwen4's built-in MTP head for drafting.** `terminal/tools/mtp_rt_qwen4.py` turns the in-file MTP layer
   into Strata's draft-layer format. `--spec 3` was best: 57-86% of drafts accepted.
3. **Fixes RDNA3 (gfx11) NaNs.** `rdna_gr.cu` had Flash Next's dimensions hard-coded; it now uses the compiled geometry.
   On gfx11 keep `STRATA_HIP_FAST_DEC=0`, or the MTP drafter produces NaN drafts.
4. **Tuning switches** (environment, in the example configs):
   - `STRATA_ROUTE_WIN=1`: window router for 256-expert models. +8% (7900) / +11% (9070), identical output.
   - `STRATA_RDNA_Q6K=1` (gfx11 only): +6% decode.
   - A hipBLASLt table tuned for Qwen4's shapes on gfx1100 (`tuning/`): +13% prompt reading on the 7900 XT.
     Make your own with `terminal/tools/hip/tune_hipblaslt.cpp` (already in Strata).
5. **Control fix** (`patches/0002`): Qwen4's chat template has off/low/high/xhigh and no "medium".
   Without this, clients that send `reasoning_effort: "medium"` get HTTP 400.

The engine patch still contains some debug tracing (`STRATA_Q4_TRACE`); it is off unless you set that variable.

## Install (Linux, AMD)

Tested on Ubuntu with ROCm 7.13 from AMD's TheRock pip wheels. NVIDIA should build too (same source), but I have not tested it.

1. **Install official Strata once** (it gives you Strata Control, its Python, and the engine's runtime libraries):
   follow Strata's `docs/INSTALL.md`. Note where its `control` folder and engine library folder are.
2. **Get the source at the base commit and apply the patch:**
   ```bash
   git clone https://github.com/Niko1221/Strata.git strata-qwen4 && cd strata-qwen4
   git checkout 781d7d55a
   git apply ../strata-qwen4-share/patches/0001-qwen4-engine.patch
   ```
3. **Build the engine** with the Qwen4 geometry. Set the architecture to your card
   (`gfx1201` = RX 9070 XT, `gfx1100` = RX 7900 XT/XTX). With TheRock wheels in a venv:
   ```bash
   R=$VENV/lib/python3.12/site-packages/_rocm_sdk_devel
   cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
     -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201 \
     -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
     -DCMAKE_PREFIX_PATH="$R;$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx120X_all"
   cmake --build build
   ```
   A full build takes 2-3 minutes. Make an engine folder: copy the official engine's runtime libraries into it,
   then put the new `strata` binary (and `strata-vision`, for image input) beside them.
4. **Download the model** from `unsloth/Qwen4-35B-A3B-GGUF`: both shards of one quant, plus `mmproj-F16.gguf` for vision.
   Shard 2 (the engram table) is identical for IQ1-Q4 quants, so keep one copy and link it.
   - 16 GB card: UD-Q4_K_XL (or Q8_0 with 64 GB RAM).
   - 20-24 GB card: UD-IQ3_XXS fits every expert in VRAM.
5. **Build the pack and the draft layer** (Python with `numpy` and llama.cpp's `gguf` package):
   ```bash
   python terminal/tools/iq_pack.py --gguf MODELS/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
          --out PACKS/qwen4-35b-ud-q4_k_xl --compat-bf16
   python terminal/tools/mtp_rt_qwen4.py --gguf MODELS/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out DATA/mtp-rt-q4k
   python terminal/tools/strata_tokenizer.py --gguf MODELS/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
          --out PACKS/qwen4-35b-ud-q4_k_xl/tokenizer --check
   ```
   Do not use the `--enorm-plus1` flag; it lowers draft acceptance. For UD-Q8_K_XL (its MTP experts are BF16),
   add `--experts-q8` to the `mtp_rt_qwen4.py` command.
6. **Apply the Control fix** inside your Strata `control` folder:
   `patch -p1 < patches/0002-control-qwen4-effort.patch`
7. **Pick a config** from `configs/` and replace the placeholders:
   `ENGINE_DIR`, `MODELS`, `PACKS`, `DATA`, `CONTROL_DIR`, `TUNING`, and `api_key`.
   Copy `configs/qwen4-35b-neutral-profile.bin` to `DATA/qwen4-35b-learned-profile.bin` as a starting expert profile;
   the server improves and saves it as you use it.
8. **Start it:** `CONTROL_DIR=/path/to/control scripts/run-strata-qwen4.sh configs/your-config.json`
   Then point any OpenAI-compatible client at `http://127.0.0.1:8090/v1`.
9. **Check your speed:** `BENCH_KEY=your-key python3 scripts/apibench.py http://127.0.0.1:8090 qwen4-35b-a3b`

## Tips

- The 16 GB config reserves 1.1 GB of VRAM (`--vram-reserve-mib 1100`) so the MTP layer fits; if loading fails, raise it.
- On the 7900 XT, fp16 KV and `--kv-grow` gave non-finite values on long prompts. int8 KV with `--kv-resident` was stable at 192K.
- Output with MTP matches greedy output without it when every expert is in VRAM. With experts in RAM, it can differ
  at near-ties, because the CPU rounds differently.

## License

Strata is MIT licensed (`LICENSE-Strata`). These patches are offered under the same license.
