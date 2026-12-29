// Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Fuse the extrema and squared deviations in one pass. Leave the final
// pairwise sum to NumPy so that its reduction order is unchanged.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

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

static PyMethodDef methods[] = {
    {"stats", stats, METH_VARARGS, "Extrema and squared deviations for finite float32 data."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_mapstats", NULL, -1, methods};
PyMODINIT_FUNC PyInit__mapstats(void) { return PyModule_Create(&module); }
