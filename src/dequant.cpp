// src/dequant.cpp — reference dequantizers (ggml-compatible).
//
// Each decoder below unpacks one block into F32, transcribed from ggml's
// dequantize_row_* reference. We read fields through byte offsets + memcpy
// (not a struct cast) so the code is correct regardless of how the mmapped
// weight happens to be aligned. The k-quant scale repacking (Q3_K/Q4_K/Q5_K)
// operates on little-endian 32-bit words exactly as ggml does, so a
// little-endian host is required; we assert it rather than silently diverge.
#include "moe/dequant.hpp"

#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>

namespace moe {
namespace {

static_assert(std::endian::native == std::endian::little,
              "k-quant dequant mirrors ggml's little-endian layout");

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("dequant: " + m); }

// ---- scalar field readers (alignment-agnostic) ----
uint16_t rd_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
float    rd_f32(const uint8_t* p) { float v;    std::memcpy(&v, p, 4); return v; }

// IEEE half -> float (handles zero/subnormal/inf/nan).
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant =  h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;                                   // +/-0
        } else {
            exp = 1;                                    // normalize subnormal
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (mant << 13);          // inf / nan
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}
float rd_half(const uint8_t* p) { return fp16_to_fp32(rd_u16(p)); }

// ---- legacy 32-element blocks ----

// block_q4_0: f16 d | 16 bytes (32 x 4-bit)
void deq_q4_0(const uint8_t* p, float* y) {
    const float d = rd_half(p);
    const uint8_t* qs = p + 2;
    for (int j = 0; j < 16; ++j) {
        y[j]      = ((qs[j] & 0x0F) - 8) * d;
        y[j + 16] = ((qs[j] >> 4)   - 8) * d;
    }
}

// block_q8_0: f16 d | 32 x int8
void deq_q8_0(const uint8_t* p, float* y) {
    const float d = rd_half(p);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
    for (int j = 0; j < 32; ++j) y[j] = qs[j] * d;
}

// ---- k-quants (QK_K = 256 element super-blocks) ----

// block_q2_K: scales[16] | qs[64] | f16 d | f16 dmin
void deq_q2_K(const uint8_t* p, float* y) {
    const uint8_t* scales = p;
    const uint8_t* q      = p + 16;
    const float d    = rd_half(p + 80);
    const float dmin = rd_half(p + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (sc & 0xF), ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

// block_q3_K: hmask[32] | qs[64] | scales[12] | f16 d
void deq_q3_K(const uint8_t* p, float* y) {
    const uint8_t* hm = p;
    const uint8_t* q  = p + 32;
    const float d_all = rd_half(p + 108);

    // Unpack the 16 six-bit scales (ggml's little-endian word shuffle).
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    std::memcpy(aux, p + 96, 12);          // fills aux[0..2]
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

// 6-bit scale/min unpack shared by Q4_K and Q5_K.
void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// block_q4_K: f16 d | f16 dmin | scales[12] | qs[128]
void deq_q4_K(const uint8_t* p, float* y) {
    const float d    = rd_half(p + 0);
    const float dmin = rd_half(p + 2);
    const uint8_t* scales = p + 4;
    const uint8_t* q      = p + 16;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
        q += 32; is += 2;
    }
}

// block_q5_K: f16 d | f16 dmin | scales[12] | qh[32] | qs[128]
void deq_q5_K(const uint8_t* p, float* y) {
    const float d    = rd_half(p + 0);
    const float dmin = rd_half(p + 2);
    const uint8_t* scales = p + 4;
    const uint8_t* qh     = p + 16;
    const uint8_t* ql     = p + 48;
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l)
            *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            *y++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}

// block_q6_K: ql[128] | qh[64] | int8 scales[16] | f16 d
void deq_q6_K(const uint8_t* p, float* y) {
    const uint8_t* ql = p + 0;
    const uint8_t* qh = p + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(p + 192);
    const float d = rd_half(p + 208);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = int((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = int((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = int((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y  += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// block_q8_K: f32 d | int8 qs[256] | int16 bsums[16]  (bsums unused here)
void deq_q8_K(const uint8_t* p, float* y) {
    const float d = rd_f32(p);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
    for (int j = 0; j < 256; ++j) y[j] = d * qs[j];
}

}  // namespace

void dequantize(DType dt, const void* src, int64_t n, float* dst) {
    if (n < 0) fail("negative element count");
    if (n == 0) return;
    if (!src || !dst) fail("null buffer");
    const uint8_t* p = static_cast<const uint8_t*>(src);

    if (dt == DType::F32) { std::memcpy(dst, p, static_cast<size_t>(n) * 4); return; }
    if (dt == DType::F16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(rd_u16(p + 2 * i));
        return;
    }

    const BlockGeom g = block_geom(dt);
    if (g.elems == 0) fail("unsupported dtype");
    if (n % static_cast<int64_t>(g.elems) != 0)
        fail("element count " + std::to_string(n) + " not a multiple of block size "
             + std::to_string(g.elems));

    const int64_t nblocks = n / static_cast<int64_t>(g.elems);
    for (int64_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = p + static_cast<size_t>(b) * g.bytes;
        float* out = dst + b * static_cast<int64_t>(g.elems);
        switch (dt) {
            case DType::Q4_0: deq_q4_0(blk, out); break;
            case DType::Q8_0: deq_q8_0(blk, out); break;
            case DType::Q2_K: deq_q2_K(blk, out); break;
            case DType::Q3_K: deq_q3_K(blk, out); break;
            case DType::Q4_K: deq_q4_K(blk, out); break;
            case DType::Q5_K: deq_q5_K(blk, out); break;
            case DType::Q6_K: deq_q6_K(blk, out); break;
            case DType::Q8_K: deq_q8_K(blk, out); break;
            default: fail("unsupported dtype");
        }
    }
}

void dequantize(const Tensor& t, std::vector<float>& out) {
    const int64_t n = t.numel();
    out.resize(static_cast<size_t>(n));
    if (n == 0) return;
    if (!t.data) fail("tensor has no data");
    dequantize(t.dtype, t.data, n, out.data());
}

}  // namespace moe
