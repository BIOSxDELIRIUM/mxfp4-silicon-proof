# Metal `MXFP4` / `NVFP4` Bridge Specification (`ggml-metal` Alignment)

**Status:** Technical layout specification and deterministic bit-parity verifier ([`scripts/verify_mxfp4_ggml_bridge.py`](scripts/verify_mxfp4_ggml_bridge.py)).  
**Scope Note:** Lean 4.33.1 verifies the algorithmic `BitVec` circuits in `Mxfp4Spec.lean` / `Proofs.lean` / `ExtendedProofs.lean`. In `verify_all.py`, `include/mxfp4_swar_ggml.h` is compiled and tested directly in C99 across all `4,096` scalar states per format and `131,072` mixed-lane packed 4-lane blocks, while Metal GPU sweeps compile the embedded kernels in `mxfp4_swar_metal.py`; `metal/mxfp4_swar_ggml.metal` hosts standalone `MXFP4` Metal examples tested by `scripts/bench_swar_vs_lut_metal.py`.

---

## 1. Block Memory Layout Alignment (`ggml` <-> `Mxfp4Spec.lean`)

### 1.1 `MXFP4` (`OCP MX v1.0`: `E2M1 × E8M0`, 32 elements per block)
- **`ggml` layout (`block_mxfp4`, `QK_MXFP4 = 32` elements = 17 bytes/block):**
  - `uint8_t d` (1 byte): **`E8M0`** block exponent (`bias = 127`, scale `2^(d - 127)`, where `d == 0xFF` denotes `NaN -> canonical 0x7E00` in Binary16).
  - `uint8_t qs[16]` (16 bytes = 32 `E2M1` nibbles): byte `j ∈ [0, 15]` holds two nibbles:
    - low nibble (bits `[3:0]`): element `j` (split-half layout) or `2j` (interleaved);
    - high nibble (bits `[7:4]`): element `j + 16` (split-half layout) or `2j + 1` (interleaved).
- **Mapping to 4-lane 64-bit SWAR (`mxfp4_swar_unpack4`):**
  - Each `uint16_t packed4` (4 consecutive nibbles) unpacks branchlessly without LUT loads into `uint64_t` / `ulong` (`4 × Binary16` in bits `[16i+15 : 16i]`).
  - Subnormal rounding (`scale ∈ [100..103]`, IEEE-754 RNE ties-to-even) and `E8M0 = 0xFF -> 0x7E00` are proved on the Lean `BitVec` model in `Mxfp4SiliconProofs` (`Proofs.lean`, `0 sorry`).

### 1.2 `NVFP4`: Signed `FP8-E4M3` (`Mxfp4Spec.lean`) vs. `ggml` Unsigned `UE4M3`
- **Signed `FP8-E4M3` (`Mxfp4Spec.lean:nvfp4ToFp16`, `include/mxfp4_swar_ggml.h:nvfp4_swar_unpack4`):**
  - Models OFP8 / OCP signed `FP8-E4M3` (`bias = 7`): bit 7 is the scale sign bit (`XOR`ed with the `E2M1` sign bit), `0x7F` and `0xFF` map to canonical quiet `NaN` (`0x7E00`), and `0x7E` / `0xFE` decode to finite `±448.0` (`±2,688.0` at `E2M1 = ±6.0`).
- **`ggml` `UE4M3` (`block_nvfp4`, `QK_NVFP4 = 64` elements = 36 bytes/block, 4 sub-blocks × 16):**
  - `uint8_t d[4]` (`UE4M3`, unsigned 7-bit `bias = 7`): `bit 7` must be `0`. Valid finite scales are `< 0x7F` (`0x00..0x7E`); `0x7F` is `NaN`; `0x80..0xFF` carry an invalid high bit (`>= 0x80`) that `ggml_validate_row_data` must reject and `ggml` scalar `to_float` must map to `qNaN`.
  - `uint8_t qs[32]` (`8` bytes / 4 `ushort` pairs per 16-element sub-block).
  - **Caller contract:** Because `nvfp4_swar_unpack4` implements signed `FP8-E4M3` (decoding `0x80..0xFE` as negative scales), `ggml` `UE4M3` consumers must validate `scale < 0x7F` or mask `scale >= 0x7F` to `0x7F` (`qNaN`) before invoking `nvfp4_swar_unpack4`.

---

## 2. Metal Kernel Integration Notes

### 2.1 Unaligned AoS Stride Access for 17-Byte `block_mxfp4`
Because `sizeof(block_mxfp4) == 17` is not 4-byte aligned, Metal kernels operating on native `ggml` AoS buffers must address blocks via `ulong` byte strides (`nb01`) and assemble `uint32_t` nibble words from byte (`uchar`) loads rather than casting `block->qs` to `(device const uint *)`. (The standalone benchmark kernel in `metal/mxfp4_swar_ggml.metal` operates on separate 16-byte-aligned SoA `qs_all` and `scales_all` buffers.)

### 2.2 Split-Half Repack (`ggml` `el[0..15]`, `el[16..31]`)
Pointwise extraction equality between the compact SWAR byte-pair compressor and explicit nibble extraction is proved in `ExtendedProofs.lean` (`ggml_split_half_repack_bijection`):
- low 4 nibbles: `v = q32 & 0x0F0F0F0Fu; c = (v | (v >> 4)) & 0x00FF00FFu; low16 = (c & 0xFFu) | ((c >> 8) & 0xFF00u)`
- high 4 nibbles: `v = (q32 >> 4) & 0x0F0F0F0Fu; c = (v | (v >> 4)) & 0x00FF00FFu; high16 = (c & 0xFFu) | ((c >> 8) & 0xFF00u)`

### 2.3 32-Bit `uint -> half2` Pre-Scaled Rescaling Order
When using pre-scaled 32-bit SWAR (`2^-13 * E2M1`, as in `scripts/bench_fused_gemv_swar_vs_lut_metal.py`, tested exhaustively across 256 byte pairs in Python rather than in Lean), accumulate the unscaled block dot product in FP32 and rescale as `(blk_sum * 8192.0f) * scale` — never precompute `8192.0f * scale`, which overflows FP32 at `E8M0 >= 0xF2`. Note that this FP32-accumulating path differs from `mxfp4ToFp16` Binary16 semantics on subnormal scales (`<= 113`) and Binary16 overflow scales (`>= 141`).

---

## 3. Standalone Compatibility Check

[`scripts/verify_mxfp4_ggml_bridge.py`](scripts/verify_mxfp4_ggml_bridge.py) verifies bit-for-bit parity on both **interleaved** and **`ggml` split-half** layouts on compiled Apple Metal GPU kernels against exact `fractions.Fraction` arithmetic (`NaN` scales `0xFF`/`0x7F`, Binary16 subnormals `E8M0 ∈ [100..103]`, overflow `>= 65,520 -> ±Inf`, and signed zero `±0.0`).
