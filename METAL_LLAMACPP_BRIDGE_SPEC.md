# Metal `MXFP4` / `NVFP4` Bridge Specification (`ggml-metal` Alignment)

**Status:** Technical layout specification and deterministic bit-parity verifier (`scripts/verify_mxfp4_ggml_bridge.py`).  
**Motivation:** Standalone differential verification and Apple M5 Pro Metal GPU measurements demonstrate that executing `NVFP4` / `MXFP4` block dequantization directly in Metal avoids single-threaded CPU fallback paths while achieving bit-exact parity (`0` mismatches across `1,048,576` Binary16 lanes) against `fractions.Fraction` and `Mxfp4Spec.lean`.

---

## 1. Block Memory Layout Alignment (`ggml` <-> `Mxfp4Spec.lean`)

### 1.1 `MXFP4` (`OCP MX v1.0`: `E2M1 × E8M0`, 32 elements per block)
- **`ggml` layout (`block_mxfp4`, `QK_MXFP4 = 32` elements = 17 bytes/block):**
  - `uint8_t d` (1 byte): **`E8M0`** block exponent (`bias = 127`, scale `2^(d - 127)`, where `d == 0xFF` denotes `NaN -> canonical 0x7E00` in Binary16).
  - `uint8_t qs[16]` (16 bytes = 32 `E2M1` nibbles): byte `j ∈ [0, 15]` holds two nibbles:
    - low nibble (bits `[3:0]`): element `j` (split-half layout) or `2j` (interleaved);
    - high nibble (bits `[7:4]`): element `j + 16` (split-half layout) or `2j + 1` (interleaved).
- **Mapping to 4-lane 64-bit SWAR (`mxfp4_swar_unpack4_metal`):**
  - Each `uint16_t packed4` (4 consecutive nibbles) unpacks branchlessly without LUT loads into `ulong out64` (`4 × Binary16` in bits `[16i+15 : 16i]`).
  - Subnormal rounding (`scale ∈ [100..103]`, IEEE-754 RNE ties-to-even) and `E8M0 = 0xFF -> 0x7E00` are verified in `Mxfp4SiliconProofs` (`Proofs.lean`, `0 sorry`).

### 1.2 `NVFP4` (`E2M1 × FP8-E4M3`, 16 elements per sub-block)
- **`ggml` layout (`block_nvfp4`, `QK_NVFP4 = 64` elements = 36 bytes/block, 4 sub-blocks × 16):**
  - `uint8_t d[4]` (`UE4M3`, unsigned 7-bit `bias = 7`: valid finite scales `< 0x7F`, `0x7F` = `NaN`, `0x80..0xFF` = invalid non-zero padding bit rejected by `ggml_validate_row_data` and mapped to `qNaN` on direct `to_float`).
  - `uint8_t qs[32]` (`8` bytes / 4 `ushort` pairs per 16-element sub-block).

---

## 2. Metal Kernel Integration Notes

1. **Unaligned AoS Stride Access for 17-Byte `block_mxfp4`:**
   Because `sizeof(block_mxfp4) == 17` is not 4-byte aligned, Metal kernels operating on native `ggml` AoS buffers must address blocks via `ulong` byte strides (`nb01`) and assemble `uint32_t` nibble words from byte (`uchar`) loads rather than casting `block->qs` to `(device const uint *)`.
2. **Split-Half Repack (`ggml` `el[0..15]`, `el[16..31]`):**
   Proven bit-exact in `ExtendedProofs.lean` (`ggml_split_half_repack_bijection`):
   - low 4 nibbles: `v = q32 & 0x0F0F0F0Fu; c = (v | (v >> 4)) & 0x00FF00FFu; low16 = (c & 0xFFu) | ((c >> 8) & 0xFF00u)`
   - high 4 nibbles: `v = (q32 >> 4) & 0x0F0F0F0Fu; c = (v | (v >> 4)) & 0x00FF00FFu; high16 = (c & 0xFFu) | ((c >> 8) & 0xFF00u)`
3. **32-Bit `uint -> half2` Rescaling Order:**
   When using pre-scaled 32-bit SWAR (`2^-13 * E2M1`), accumulate the unscaled block dot product in FP32 and rescale as `(blk_sum * 8192.0f) * scale` — never precompute `8192.0f * scale`, which overflows FP32 at `E8M0 >= 0xF2`.

---

## 3. Standalone Compatibility Check

[`scripts/verify_mxfp4_ggml_bridge.py`](scripts/verify_mxfp4_ggml_bridge.py) verifies bit-for-bit parity on both **interleaved** and **`ggml` split-half** layouts on compiled Apple Metal GPU kernels against exact `fractions.Fraction` arithmetic (`NaN` scales `0xFF`/`0x7F`, Binary16 subnormals `E8M0 ∈ [100..103]`, overflow `>= 65,520 -> ±Inf`, and signed zero `±0.0`).
