// Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Linux OpenMP kernels for particle spectra and volumes. Keep strict FP32
// operations even on hosts that support fused multiply-add.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <fenv.h>

#if defined(__x86_64__)
#include <immintrin.h>
#define SIMD __attribute__((target("avx2")))
static int has_simd(void) { return __builtin_cpu_supports("avx2"); }
#else
#include <arm_neon.h>
#define SIMD
static int has_simd(void) { return 1; }
#endif

static int overlap(Py_buffer a, Py_buffer b) {
    uintptr_t x = (uintptr_t)a.buf, y = (uintptr_t)b.buf;
    return x <= y ? y - x < (uintptr_t)a.len : x - y < (uintptr_t)b.len;
}

static PyObject *finish(Py_buffer **buffers, int ok) {
    for (; *buffers; ++buffers) PyBuffer_Release(*buffers);
    return PyErr_Occurred() ? NULL : PyBool_FromLong(ok);
}

// Encode the existing compact particle format without allocating FP32
// deviation images. The FFT and double precision offset reduction stay in torch.
static SIMD int encode(const float *x, Py_ssize_t size, float offset, float *step, int8_t *dst) {
    float peak = 0;
    int invalid = 0;
    #pragma omp simd reduction(max:peak) reduction(|:invalid)
    for (Py_ssize_t i = 0; i < size; ++i) {
        float d = fabsf(x[i] - offset);
        invalid |= !isfinite(d);
        if (d > peak) peak = d;
    }
    if (invalid || !isfinite(*step)) return 0;
    float scale = fmaxf(1e-30f, fmaxf(*step, peak / 127.f));
    *step = scale;
    // The scale bounds the quotient by 127 (within FP32 rounding).
    // Divide directly, then round to nearest even before narrowing.
    Py_ssize_t i = 0;
#if defined(__x86_64__)
    __m256 off = _mm256_set1_ps(offset), s = _mm256_set1_ps(scale);
    for (; i + 8 <= size; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), off);
        __m256i q = _mm256_cvtps_epi32(_mm256_div_ps(d, s));
        __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        _mm_storel_epi64((__m128i *)(dst + i), _mm_packs_epi16(words, words));
    }
#else
    float32x4_t off = vdupq_n_f32(offset), s = vdupq_n_f32(scale);
    for (; i + 8 <= size; i += 8) {
        float32x4_t a = vsubq_f32(vld1q_f32(x + i), off);
        float32x4_t b = vsubq_f32(vld1q_f32(x + i + 4), off);
        int16x4_t lo = vmovn_s32(vcvtnq_s32_f32(vdivq_f32(a, s)));
        int16x4_t hi = vmovn_s32(vcvtnq_s32_f32(vdivq_f32(b, s)));
        vst1_s8(dst + i, vmovn_s16(vcombine_s16(lo, hi)));
    }
#endif
    for (; i < size; ++i)
        dst[i] = (int8_t)nearbyintf((x[i] - offset) / scale);
    return 1;
}

static PyObject *pack(PyObject *self, PyObject *args) {
    Py_buffer x, offset, step, dst;
    int threads;
    if (!PyArg_ParseTuple(args, "y*y*w*w*i", &x, &offset, &step, &dst, &threads)) return NULL;
    Py_ssize_t rows = offset.len / sizeof(float);
    int ok = 0;
    if (threads < 1 || threads > 1024 || !rows || offset.len % sizeof(float) || step.len != offset.len ||
        x.len % offset.len || x.len / (Py_ssize_t)sizeof(float) != dst.len || !x.len ||
        overlap(step, x) || overlap(step, offset) || overlap(dst, x) || overlap(dst, offset) || overlap(dst, step) ||
        ((uintptr_t)x.buf | (uintptr_t)offset.buf | (uintptr_t)step.buf) % _Alignof(float)) {
        PyErr_SetString(PyExc_ValueError, "invalid particle buffers");
        goto done;
    }
    if (!has_simd() || fegetround() != FE_TONEAREST) goto done;
    Py_ssize_t size = dst.len / rows;
    if (threads > rows) threads = (int)rows;
    ok = 1;
    Py_BEGIN_ALLOW_THREADS
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(&:ok)
    for (Py_ssize_t j = 0; j < rows; ++j) {
        ok &= encode((float *)x.buf + j * size, size, ((float *)offset.buf)[j],
                     (float *)step.buf + j, (int8_t *)dst.buf + j * size);
    }
    Py_END_ALLOW_THREADS
done:
    return finish((Py_buffer *[]){&x, &offset, &step, &dst, NULL}, ok);
}

// Compute squared magnitudes directly from interleaved complex64 data.
// No FMA contraction. The shell normalization and GEMM stay in torch.
static SIMD void squares(const float *src, float *dst, Py_ssize_t n) {
    #pragma omp simd
    for (Py_ssize_t i = 0; i < n; ++i) {
        float re = src[2*i], im = src[2*i+1];
        dst[i] = re * re + im * im;
    }
}

static PyObject *power(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    int threads;
    if (!PyArg_ParseTuple(args, "y*w*i", &src, &dst, &threads)) return NULL;
    int ok = 0;
    if (threads < 1 || threads > 1024 || overlap(src, dst) || src.len % (2 * sizeof(float)) || src.len / 2 != dst.len ||
        ((uintptr_t)src.buf | (uintptr_t)dst.buf) % _Alignof(float)) {
        PyErr_SetString(PyExc_ValueError, "invalid spectrum buffers");
        goto done;
    }
    if (!has_simd()) goto done;
    const Py_ssize_t n = dst.len / sizeof(float);
    const Py_ssize_t block = 16384;
    Py_BEGIN_ALLOW_THREADS
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (Py_ssize_t i = 0; i < n; i += block)
        squares((const float *)src.buf + 2*i, (float *)dst.buf + i, n - i < block ? n - i : block);
    Py_END_ALLOW_THREADS
    ok = 1;
done:
    return finish((Py_buffer *[]){&src, &dst, NULL}, ok);
}

static PyMethodDef methods[] = {
    {"power", power, METH_VARARGS, "Compute FP32 squared magnitudes of a complex64 spectrum."},
    {"pack", pack, METH_VARARGS, "Update per-image FP32 steps and fill compact image codes."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_cpu", NULL, -1, methods};
PyMODINIT_FUNC PyInit__cpu(void) { return PyModule_Create(&module); }
