// Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Fuse the extrema and squared deviations in one pass. Leave the final
// pairwise sum to NumPy so that its reduction order is unchanged.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

// Two surface dots at a time. Keep the distance expression and atom
// order of scipy.cdist followed by numpy.argmin, including first ties.
typedef double Pair __attribute__((vector_size(16)));
#if defined(__aarch64__)
#include <arm_neon.h>
#define pair_sqrt vsqrtq_f64
#else
#include <emmintrin.h>
#define pair_sqrt _mm_sqrt_pd
#endif

static void score(const double *dots, Py_ssize_t rows, const double *xyz, const double *radius,
                  const uint8_t *bonded, const uint8_t *hb, const uint8_t *dummy, Py_ssize_t n,
                  int acceptor, double limit, double reward, double penalty, double *out) {
    for (Py_ssize_t i = 0; i < rows; i += 2) {
        Py_ssize_t other = i+1 < rows ? i+1 : i;
        Pair x = {dots[3*i], dots[3*other]};
        Pair y = {dots[3*i+1], dots[3*other+1]};
        Pair z = {dots[3*i+2], dots[3*other+2]};
        double best[2] = {INFINITY, INFINITY};
        int hydrogen[2] = {0, 0}, drop[2] = {0, 0};
        for (Py_ssize_t j = 0; j < n; ++j) {
            if (dummy[j] && (bonded[j] || !acceptor)) continue;
            Pair dx = x - xyz[3*j], dy = y - xyz[3*j+1], dz = z - xyz[3*j+2];
            Pair d = pair_sqrt(dx*dx + dy*dy + dz*dz);
            if (bonded[j]) {
                drop[0] |= d[0] < radius[j];
                drop[1] |= d[1] < radius[j];
                if (drop[0] && drop[1]) break;
            } else {
                Pair gap = d - radius[j];
                for (int k = 0; k < 2; ++k) {
                    if (gap[k] < best[k] || isnan(gap[k])) {
                        best[k] = gap[k];
                        hydrogen[k] = hb[j];
                    }
                }
            }
        }
        for (int k = 0; k < 2 && i+k < rows; ++k) {
            double g = best[k];
            int close = hydrogen[k] && g < -limit;
            double overlap = -0.5 * (close ? g + limit : g);
            out[i+k] = drop[k] ? NAN : !(g <= 0 && isfinite(g)) ? 0.0 :
                       (hydrogen[k] && !close ? reward : -penalty) * overlap;
        }
    }
}

static PyObject *scores(PyObject *self, PyObject *args) {
    Py_buffer dots, xyz, radius, bonded, hb, dummy;
    int acceptor;
    double limit, reward, penalty;
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*pddd", &dots, &xyz, &radius, &bonded, &hb,
                          &dummy, &acceptor, &limit, &reward, &penalty)) return NULL;
    Py_ssize_t rows = dots.len / 24, n = xyz.len / 24;
    PyObject *result = NULL;
    if (dots.len % 24 || xyz.len % 24 || radius.len != n*8 || bonded.len != n ||
        hb.len != n || dummy.len != n ||
        (((uintptr_t)dots.buf | (uintptr_t)xyz.buf | (uintptr_t)radius.buf) & 7)) {
        PyErr_SetString(PyExc_ValueError, "invalid contact buffers");
    } else {
        result = PyBytes_FromStringAndSize(NULL, rows*8);
        if (result) {
            double *out = (double *)PyBytes_AS_STRING(result);
            score(dots.buf, rows, xyz.buf, radius.buf, bonded.buf, hb.buf, dummy.buf, n,
                  acceptor, limit, reward, penalty, out);
        }
    }
    PyBuffer_Release(&dots);
    PyBuffer_Release(&xyz);
    PyBuffer_Release(&radius);
    PyBuffer_Release(&bonded);
    PyBuffer_Release(&hb);
    PyBuffer_Release(&dummy);
    return result;
}

// Fuse the extrema and squared deviations in one pass. Leave the final
// pairwise sum to NumPy so that its reduction order is unchanged.
// A fixed lane count lets the compiler vectorize across independent
// accumulators. Keep the lane order identical for in-place writes and ties.
static inline __attribute__((always_inline))
void extrema(const float *src, float *dst, Py_ssize_t n, float mean,
             float *restrict lo, float *restrict hi, int lanes) {
    for (int j = 0; j < lanes; ++j) {
        lo[j] = INFINITY;
        hi[j] = -INFINITY;
    }
    for (Py_ssize_t i = 0; i < n; i += lanes) {
        #pragma omp simd
        for (int j = 0; j < lanes; ++j) {
            float x = src[i + j], d = x - mean;
            lo[j] = lo[j] < x ? lo[j] : x;
            hi[j] = hi[j] > x ? hi[j] : x;
            dst[i + j] = d * d;
        }
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void avx_stats(const float *src, float *dst, Py_ssize_t n, float mean, float *lo, float *hi) {
    extrema(src, dst, n, mean, lo, hi, 8);
}
#endif

static int native_float(const char *format) {
    // MRC readers can expose an explicit native byte order.
    const uint16_t one = 1;
    char endian = *(const unsigned char *)&one ? '<' : '>';
    if (*format == endian || *format == '=' || *format == '@') ++format;
    return strcmp(format, "f") == 0;
}

static PyObject *stats(PyObject *self, PyObject *args) {
    PyObject *data, *work;
    Py_buffer src, dst;
    float mean;
    int narrow = 0;
    if (!PyArg_ParseTuple(args, "OOf|p", &data, &work, &mean, &narrow)) return NULL;
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (PyObject_GetBuffer(data, &src, flags)) return NULL;
    if (PyObject_GetBuffer(work, &dst, flags | PyBUF_WRITABLE)) {
        PyBuffer_Release(&src);
        return NULL;
    }
    PyObject *result = NULL;
    if (src.len > dst.len || !native_float(src.format) || !native_float(dst.format)
            || src.itemsize != sizeof(float) || dst.itemsize != sizeof(float)
            || ((uintptr_t)src.buf | (uintptr_t)dst.buf) % _Alignof(float)) {
        PyErr_SetString(PyExc_ValueError, "expected aligned native float32 arrays with sufficient workspace");
        goto done;
    }
    Py_ssize_t n = src.len / sizeof(float), end = n / 8 * 8;
    const float *x = src.buf;
    float *y = dst.buf;
    float lo[8], hi[8];
    int lanes = 4;
    Py_BEGIN_ALLOW_THREADS
#if defined(__x86_64__)
    if (!narrow && __builtin_cpu_supports("avx2")) {
        lanes = 8;
        avx_stats(x, y, end, mean, lo, hi);
    }
#endif
    if (lanes == 4) {
        extrema(x, y, end, mean, lo, hi, 4);
    }
    for (int j = 1; j < lanes; ++j) {
        if (lo[j] < lo[0]) lo[0] = lo[j];
        if (hi[j] > hi[0]) hi[0] = hi[j];
    }
    for (Py_ssize_t i = end; i < n; ++i) {
        if (x[i] < lo[0]) lo[0] = x[i];
        if (x[i] > hi[0]) hi[0] = x[i];
        float d = x[i] - mean;
        y[i] = d * d;
    }
    Py_END_ALLOW_THREADS
    result = Py_BuildValue("ff", lo[0], hi[0]);
done:
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    return result;
}

// Advance the 624-word MT19937 state without producing or tempering outputs.
// Each range reads a different part of the ring, so the compiler can use
// SIMD on consecutive words. The final word wraps to the updated first one.
static inline uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t v = (a & 0x80000000u) | (b & 0x7fffffffu);
    return (v >> 1) ^ ((0u - (b & 1u)) & 0x9908b0dfu);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__linux__)
__attribute__((target_clones("avx2", "default")))
#endif
static void advance(uint32_t *s, int rounds) {
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < 227; ++i)
            s[i] = s[i + 397] ^ mix(s[i], s[i + 1]);
        for (int i = 227; i < 623; ++i)
            s[i] = s[i - 227] ^ mix(s[i], s[i + 1]);
        s[623] = s[396] ^ mix(s[623], s[0]);
    }
}

static PyObject *twist(PyObject *self, PyObject *args) {
    uint32_t words[624];
    const char *data;
    Py_ssize_t size;
    int rounds;
    if (!PyArg_ParseTuple(args, "y#i", &data, &size, &rounds)) return NULL;
    if (size != sizeof(words) || rounds < 0) {
        PyErr_SetString(PyExc_ValueError, "expected 624 words and a nonnegative twist count");
        return NULL;
    }
    memcpy(words, data, sizeof(words));
    Py_BEGIN_ALLOW_THREADS
    advance(words, rounds);
    Py_END_ALLOW_THREADS
    return PyBytes_FromStringAndSize((const char *)words, sizeof(words));
}

// Advance by a non-integral number of twists at a volume boundary.
// The next 624 raw words then follow directly from this rotated ring.
static void skip_words(uint32_t *state, int count) {
    advance(state, count / 624);
    int shift = count % 624;
    if (shift) {
        uint32_t next[624];
        memcpy(next, state + shift, (624 - shift) * sizeof(uint32_t));
        advance(state, 1);
        memcpy(next + 624 - shift, state, shift * sizeof(uint32_t));
        memcpy(state, next, sizeof(next));
    }
}

static PyObject *checkpoints(PyObject *self, PyObject *args) {
    uint32_t words[624];
    const char *data;
    Py_ssize_t size;
    int n, count, rounds;
    if (!PyArg_ParseTuple(args, "y#iii", &data, &size, &n, &count, &rounds)) return NULL;
    if (size != sizeof(words) || n < 16 || n > (1 << 29) || count < 1 || count > 8 ||
            rounds < 1 || rounds > 256) {
        PyErr_SetString(PyExc_ValueError, "invalid checkpoint dimensions");
        return NULL;
    }
    int stride = rounds * 624;
    int blocks = (n + stride - 1) / stride;
    Py_ssize_t rows = (Py_ssize_t)count * (blocks + (n % 16 != 0));
    if (rows > (256 << 20) / (Py_ssize_t)sizeof(words)) return PyErr_NoMemory();
    PyObject *result = PyByteArray_FromStringAndSize(NULL, rows * sizeof(words));
    if (!result) return NULL;
    char *out = PyByteArray_AS_STRING(result);
    memcpy(words, data, sizeof(words));
    Py_BEGIN_ALLOW_THREADS
    for (int v = 0; v < count; ++v) {
        for (int i = 0; i < n; i += stride) {
            memcpy(out, words, sizeof(words));
            out += sizeof(words);
            skip_words(words, n - i < stride ? n - i : stride);
        }
        // torch.randn overwrites an incomplete final SIMD group with
        // sixteen fresh samples, advancing the next volume by 16 more.
        if (n % 16) {
            memcpy(out, words, sizeof(words));
            out += sizeof(words);
            skip_words(words, 16);
        }
    }
    Py_END_ALLOW_THREADS
    return result;
}

static PyMethodDef methods[] = {
    {"scores", scores, METH_VARARGS, "FP64 surface contact scores, NaN inside bonded atoms."},
    {"stats", stats, METH_VARARGS, "Extrema and squared deviations for finite float32 data."},
    {"checkpoints", checkpoints, METH_VARARGS, "MT19937 states for independent CUDA blocks."},
    {"twist", twist, METH_VARARGS, "Advance a packed MT19937 state by whole twists."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_mapstats", NULL, -1, methods};
PyMODINIT_FUNC PyInit__mapstats(void) { return PyModule_Create(&module); }
