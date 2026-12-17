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

// PyArg_ParseTuple owns cleanup until all the arguments have parsed.
static int float_output(PyObject *obj, void *ptr) {
    if (!obj) {
        PyBuffer_Release(ptr);
        return 1;
    }
    if (PyObject_GetBuffer(obj, ptr, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) return 0;
    return Py_CLEANUP_SUPPORTED;
}

static int valid_output(Py_buffer dst, Py_buffer **inputs, int threads) {
    if (threads < 1 || threads > 1024 || dst.itemsize != 4 || strcmp(dst.format, "f") ||
        (uintptr_t)dst.buf % sizeof(float)) return 0;
    for (; *inputs; ++inputs)
        if ((uintptr_t)(*inputs)->buf % sizeof(float) || overlap(**inputs, dst)) return 0;
    return 1;
}

static PyObject *finish(Py_buffer **buffers, int ok) {
    for (; *buffers; ++buffers) PyBuffer_Release(*buffers);
    return PyErr_Occurred() ? NULL : PyBool_FromLong(ok);
}

// Rotate x, y and z together. The fourth lane is unused. These vector
// operations compile to SSE on x86-64 and NEON on AArch64 (GCC/Clang).
typedef float Vec4 __attribute__((vector_size(16)));

static inline Vec4 coordinates(Vec4 u, Vec4 v, float kx, float ky, int n) {
    Vec4 q = kx * u + ky * v;
    Vec4 g = (q + (float)(n / 2) + 0.5f) / (float)n * 2.f - 1.f;
    return ((g + 1.f) * (float)n - 1.f) * 0.5f;
}

static void slices(const float *ft, const float *angles, const float *kx, const float *ky,
                   const float *checker, float *out, int rows, int points, int n, int interleaved, int threads) {
    const int channel = interleaved ? 1 : n*n*n;
    const int stride = interleaved ? 2 : 1;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < rows; ++i) {
        const float *a = angles + 9LL*i;
        Vec4 u = {a[0], a[1], a[2], 0}, v = {a[3], a[4], a[5], 0};
        float *dst = out + 2LL*i*points;
        for (int j = 0; j < points; ++j) {
            Vec4 q = coordinates(u, v, kx[j], ky[j], n);
            float x = q[0], y = q[1], z = q[2], re = 0, im = 0;
            if (x >= -1 && x < n && y >= -1 && y < n && z >= -1 && z < n) {
                int X = floorf(x), Y = floorf(y), Z = floorf(z);
                // Most points have all eight neighbours. Only the outer
                // layer needs bounds checks for individual contributions.
                int inner = (unsigned)X < (unsigned)(n-1) && (unsigned)Y < (unsigned)(n-1) &&
                            (unsigned)Z < (unsigned)(n-1);
                float wx[2] = {X+1-x, x-X}, wy[2] = {Y+1-y, y-Y}, wz[2] = {Z+1-z, z-Z};
                for (int dz = 0; dz < 2; ++dz) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            if (!inner && ((unsigned)(X + dx) >= (unsigned)n || (unsigned)(Y + dy) >= (unsigned)n ||
                                (unsigned)(Z + dz) >= (unsigned)n)) continue;
                            float w = wx[dx] * wy[dy] * wz[dz];
                            int offset = stride * (((Z+dz)*n + Y+dy)*n + X+dx);
                            re += ft[offset] * w;
                            im += ft[offset + channel] * w;
                        }
                    }
                }
            }
            dst[2LL*j] = re * checker[j];
            dst[2LL*j + 1] = im * checker[j];
        }
    }
}

static PyObject *project(PyObject *self, PyObject *args) {
    Py_buffer ft, a, x, y, check, dst;
    int n, cl, threads;
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*O&ipi", &ft, &a, &x, &y, &check, float_output, &dst, &n, &cl, &threads))
        return NULL;
    Py_buffer *buffers[] = {&dst, &ft, &a, &x, &y, &check, NULL};
    Py_ssize_t rows = a.len / 36, points = x.len / 4;
    int valid = n > 0 && n <= 1024 && ft.len == 8LL*n*n*n && rows > 0 && rows <= INT_MAX &&
                points > 0 && points <= INT_MAX && rows <= PY_SSIZE_T_MAX / 8 / points &&
                a.len == 36*rows && x.len == 4*points && y.len == x.len && check.len == x.len &&
                dst.len == 8*rows*points && valid_output(dst, buffers+1, threads);
    if (valid) {
        if (threads > rows) threads = (int)rows;
        Py_BEGIN_ALLOW_THREADS
        slices(ft.buf, a.buf, x.buf, y.buf, check.buf, dst.buf, rows, points, n, cl, threads);
        Py_END_ALLOW_THREADS
    }
    return finish(buffers, valid);
}

// Keep one tile of voxel directions and the two leading scores in L1.
// GCC dispatches at runtime on x86. The default also works on AArch64.
#if defined(__GNUC__) && !defined(__clang__)
// The comparisons use finite, normalized inputs. Permit vector comparisons
// without changing the order of the FP64 products or enabling contraction.
__attribute__((optimize("no-trapping-math")))
#endif
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__GLIBC__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
static void nearest(const double *v, const double *axes, int32_t *out, int n, int cones, int threads) {
    enum { TILE = 128 };
    #pragma omp parallel for schedule(static) num_threads(threads) if(n >= 2048)
    for (int64_t start = 0; start < n; start += TILE) {
        int count = n - start < TILE ? n - start : TILE;
        double x[TILE] = {0}, y[TILE] = {0}, z[TILE] = {0};
        double best[TILE] = {0}, second[TILE] = {0}, winner[TILE] = {0};
        for (int j = 0; j < count; ++j) {
            const double *p = v + 3*(start + j);
            x[j] = p[0];
            y[j] = p[1];
            z[j] = p[2];
        }
        for (int i = 0; i < cones; ++i) {
            const double *a = axes + 3LL*i;
            #pragma omp simd
            for (int j = 0; j < TILE; ++j) {
                double d = fabs(x[j]*a[0] + y[j]*a[1] + z[j]*a[2]);
                double other = d > best[j] ? best[j] : d;
                second[j] = other > second[j] ? other : second[j];
                winner[j] = d > best[j] ? (double)i : winner[j];
                best[j] = d > best[j] ? d : best[j];
            }
        }
        // Unit vectors, three products and two additions. Use the original
        // NumPy block for ties and gaps within 64 double epsilons of a tie.
        for (int j = 0; j < count; ++j)
            out[start+j] = best[j] - second[j] > 64*DBL_EPSILON ? (int32_t)winner[j] : -1;
    }
}

static PyObject *nearest_cones(PyObject *self, PyObject *args) {
    Py_buffer v, axes;
    int threads;
    if (!PyArg_ParseTuple(args, "y*y*i", &v, &axes, &threads)) return NULL;
    PyObject *result = NULL;
    Py_ssize_t n = v.len / 24, cones = axes.len / 24;
    if (threads < 1 || threads > 4 || n > INT_MAX || cones > INT_MAX || !cones || v.len % 24 || axes.len % 24 ||
        (uintptr_t)v.buf % 8 || (uintptr_t)axes.buf % 8) {
        PyErr_SetString(PyExc_ValueError, "expected aligned triples of doubles");
    } else if ((result = PyBytes_FromStringAndSize(NULL, n * sizeof(int32_t)))) {
        int32_t *out = (int32_t *)PyBytes_AS_STRING(result);
        Py_BEGIN_ALLOW_THREADS
        nearest(v.buf, axes.buf, out, n, cones, threads);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&v);
    PyBuffer_Release(&axes);
    return result;
}

#if defined(__x86_64__)
// Eight adjacent output voxels per vector. Match the unfused CPU matrix
// product and grid_sample corner order; a masked gather pads with zero.
typedef float F8 __attribute__((vector_size(32)));
typedef int I8 __attribute__((vector_size(32)));

static SIMD inline F8 coord(F8 x, F8 y, F8 z, const float *m, int n) {
    F8 p = x*m[0] + y*m[1] + z*m[2];
    F8 g = (p + (float)(n/2) + .5f) / (float)n * 2.f - 1.f;
    F8 q = ((g + 1.f) * (float)n - 1.f) * .5f;
    // Bound off-grid indices before conversion and integer address arithmetic.
    return _mm256_min_ps(_mm256_max_ps(q, _mm256_set1_ps(-2.f)), _mm256_set1_ps((float)n));
}

static SIMD void rotate(const float *src, const float *rot, const float *t, float *out, int rows, int n, int threads, int channels) {
    const int cube = n*n*n;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int slab = 0; slab < rows*n; ++slab) {
        const int row = slab/n, mid = n/2;
        const float *m = rot + 9*row, *u = t + 3*row;
        F8 z = _mm256_set1_ps((float)(slab%n-mid) - u[2]);
        for (int y0 = 0; y0 < n; ++y0) {
            F8 y = _mm256_set1_ps((float)(y0-mid) - u[1]);
            for (int x0 = 0; x0 < n; x0 += 8) {
                F8 x = (F8){0, 1, 2, 3, 4, 5, 6, 7} + (float)(x0-mid) - u[0];
                F8 px = coord(x, y, z, m, n), py = coord(x, y, z, m+3, n), pz = coord(x, y, z, m+6, n);
                F8 fx = _mm256_floor_ps(px), fy = _mm256_floor_ps(py), fz = _mm256_floor_ps(pz);
                I8 X = (I8)_mm256_cvttps_epi32(fx), Y = (I8)_mm256_cvttps_epi32(fy), Z = (I8)_mm256_cvttps_epi32(fz);
                F8 wx[2] = {fx+1.f-px, px-fx}, wy[2] = {fy+1.f-py, py-fy}, wz[2] = {fz+1.f-pz, pz-fz};
                F8 v = _mm256_setzero_ps(), envelope = _mm256_setzero_ps();
                for (int corner = 0; corner < 8; ++corner) {
                    int dx = corner & 1, dy = (corner >> 1) & 1, dz = corner >> 2;
                    I8 ix = X + dx, iy = Y + dy, iz = Z + dz;
                    I8 valid = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (iz >= 0) & (iz < n);
                    I8 index = (iz*n + iy)*n + ix;
                    F8 val = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), src, (__m256i)index, (F8)valid, 4);
                    F8 weight = wx[dx]*wy[dy]*wz[dz];
                    v += val*weight;
                    if (channels == 2) {
                        F8 w = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), src+cube, (__m256i)index, (F8)valid, 4);
                        envelope += w*weight;
                    }
                }
                // Output layout is [rotation, channel, z, y, x].
                float *dst = out + (long long)row*channels*cube + ((slab%n)*n + y0)*n + x0;
                _mm256_storeu_ps(dst, v);
                if (channels == 2) _mm256_storeu_ps(dst + cube, envelope);
            }
        }
    }
}

static PyObject *rotate_map(PyObject *self, PyObject *args) {
    Py_buffer src, rot, shift, dst;
    int n, threads;
    if (!has_simd()) Py_RETURN_FALSE;
    if (!PyArg_ParseTuple(args, "y*y*y*O&ii", &src, &rot, &shift, float_output, &dst, &n, &threads)) return NULL;
    Py_buffer *buffers[] = {&dst, &src, &rot, &shift, NULL};
    Py_ssize_t rows = rot.len / 36;
    int ok = n >= 8 && n <= 256 && n % 8 == 0 && rows > 0 && rows <= 65535 &&
             (src.len == 4LL*n*n*n || src.len == 8LL*n*n*n) && rot.len == 36*rows && shift.len == 12*rows &&
             dst.len == rows*src.len && valid_output(dst, buffers+1, threads);
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        rotate(src.buf, rot.buf, shift.buf, dst.buf, (int)rows, n, threads, src.len == 8LL*n*n*n ? 2 : 1);
        Py_END_ALLOW_THREADS
    }
    return finish(buffers, ok);
}
#endif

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
#if defined(__x86_64__)
    {"rotate_map", rotate_map, METH_VARARGS, "Rotate a cubic FP32 density and optional envelope into a batch of maps."},
#endif
    {"nearest_cones", nearest_cones, METH_VARARGS, "Closest cone for unit FP64 triples, -1 for uncertain rows."},
    {"project", project, METH_VARARGS, "Project a pair of FP32 channels to interleaved complex slices."},
    {"power", power, METH_VARARGS, "Compute FP32 squared magnitudes of a complex64 spectrum."},
    {"pack", pack, METH_VARARGS, "Update per-image FP32 steps and fill compact image codes."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_cpu", NULL, -1, methods};
PyMODINIT_FUNC PyInit__cpu(void) { return PyModule_Create(&module); }
