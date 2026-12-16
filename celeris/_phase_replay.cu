// Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

/*
   AVX implementation of sin, cos, sincos, exp and log

   Based on "sse_mathfun.h", by Julien Pommier
   http://gruntthepeon.free.fr/ssemath/

   Copyright (C) 2012 Giovanni Garberoglio
   Interdisciplinary Laboratory for Computational Science (LISC)
   Fondazione Bruno Kessler and University of Trento
   via Sommarive, 18
   I-38123 Trento (Italy)

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely, subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software
     in a product, an acknowledgment in the product documentation would be
     appreciated but is not required.
  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.
  3. This notice may not be removed or altered from any source distribution.

  (this is the zlib license)
*/
// Altered CUDA scalar implementation of the Cephes polynomials used by
// PyTorch's AVX2 CPU normal fill. The Gaussian transform only needs
// log on [2^-24,1] and sin/cos on [0,2pi). No fast math.
__device__ float log_unit(float u) {
    unsigned bits = __float_as_uint(u);
    float m = __uint_as_float((bits & 0x7fffff) | 0x3f000000);
    bool low = m < 0.707106781186547524f;
    float e = int(bits >> 23) - 126 - int(low);
    float x = (m - 1.f) + (low ? m : 0.f);
    float z = x * x;
    float p = 7.0376836292e-2f;
    p = p*x - 1.1514610310e-1f;
    p = p*x + 1.1676998740e-1f;
    p = p*x - 1.2420140846e-1f;
    p = p*x + 1.4249322787e-1f;
    p = p*x - 1.6668057665e-1f;
    p = p*x + 2.0000714765e-1f;
    p = p*x - 2.4999993993e-1f;
    p = p*x + 3.3333331174e-1f;
    float y = p*x*z - e*2.12194440e-4f;
    return (x + (y - 0.5f*z)) + e*0.693359375f;
}

__device__ float uniform(unsigned x) {
    x ^= x >> 11;
    x ^= (x << 7) & 0x9d2c5680u;
    x ^= (x << 15) & 0xefc60000u;
    x ^= x >> 18;
    return (x & 0xffffffu) * (1.f / 16777216.f);
}

__device__ void normal_pair(float *out, unsigned a, unsigned b, int remaining) {
    float r = sqrtf(-2.f * log_unit(1.f - uniform(a)));
    float angle = uniform(b) * 6.283185307179586f;
    int j = (int(angle * 1.27323954473516f) + 1) & ~1;
    float x = ((angle - j*0.78515625f) - j*2.4187564849853515625e-4f) - j*3.77489497744594108e-8f;
    float z = x*x;
    float s = ((-1.9515295891e-4f*z + 8.3321608736e-3f)*z - 1.6666654611e-1f)*z*x + x;
    float c = (((2.443315711809948e-5f*z - 1.388731625493765e-3f)*z + 4.166664568298827e-2f)*z*z
               - 0.5f*z) + 1.f;
    float sn = j & 2 ? c : s;
    float cs = j & 2 ? s : c;
    out[0] = __fadd_rn(r * ((j + 2) & 4 ? -cs : cs), 0.f);
    if (remaining > 8) out[8] = __fadd_rn(r * (j & 4 ? -sn : sn), 0.f);
}

__device__ unsigned next_word(const unsigned *state, int i) {
    unsigned b = state[(i + 1) % 624];
    unsigned v = (state[i] & 0x80000000u) | (b & 0x7fffffffu);
    return state[(i + 397) % 624] ^ (v >> 1) ^ ((0u - (b & 1u)) & 0x9908b0dfu);
}

// 208 words per wave. The nearest updated dependency is 227 words
// behind. Two barriers protect the old and new ring values respectively.
extern "C" __global__ void replay(const unsigned *starts, float *out, int n, int rounds) {
    __shared__ unsigned ring[624];
    int t = threadIdx.x;
    // The tail block overwrites the last 16 outputs with fresh
    // uniforms. Exclude that range from all other blocks.
    bool tail = n % 16 && blockIdx.x == gridDim.x - 1;
    int base = tail ? n - 16 : blockIdx.x * rounds * 624;
    int limit = !tail && n % 16 ? n - 16 : n;
    for (int i = t; i < 624; i += 104)
        ring[i] = starts[blockIdx.x*624 + i];
    __syncthreads();
    int lane = (t / 8)*16 + t%8;
    for (int k = 0; k < rounds && base < limit; ++k, base += 624) {
        #pragma unroll
        for (int wave = 0; wave < 624; wave += 208) {
            int i = wave + lane;
            unsigned a = next_word(ring, i);
            unsigned b = next_word(ring, i+8);
            __syncthreads();
            ring[i] = a;
            ring[i+8] = b;
            __syncthreads();
            if (base+i < limit) normal_pair(out+base+i, a, b, limit-base-i);
        }
    }
}
