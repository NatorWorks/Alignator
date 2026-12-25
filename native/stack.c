/* Rechenkern von Alignator: robustes Stapeln je Pixel.
 * Keine Threads und kein globaler Zustand; Python ruft ihn parallel für Bildstreifen auf. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define LANES 64
#define MAXN 1024
#define PAD 4

#define FN(x) x##_sse
#define TARGET __attribute__((target("sse4.1")))
#include "stack_impl.h"
#include "raw_impl.h"
#undef FN
#undef TARGET
#define FN(x) x##_avx2
#define TARGET __attribute__((target("avx2,fma")))
#include "stack_impl.h"
#include "raw_impl.h"

static int has_avx2(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

API int st_version(void) { return 2; }

/* -1: Parameterfehler, -2: kein Speicher, sonst Zahl verworfener Einzelwerte */
API int64_t st_stack(const uint16_t *const *frames, const uint8_t *const *valid,
                     const int32_t *offset, const float *weight, int n, int64_t count, int method,
                     float kappa, float mad_scale, const float *model, uint8_t *const *strong,
                     float strong_kappa, float *out)
{
    if (n < 1 || n > MAXN || count < 0) return -1;
    uint32_t *buf = malloc((size_t)n * LANES * sizeof *buf);
    /* Batcher-Netz für beliebiges n */
    uint16_t *net = malloc((size_t)n * 64 * 2 * sizeof *net);
    if (!buf || !net) { free(buf); free(net); return -2; }
    int pairs = 0, t = 1;
    while (t < n) t *= 2;
    for (int p = t / 2; p > 0; p /= 2) {
        int q = t / 2, r = 0, d = p;
        while (d > 0) {
            for (int i = 0; i < n - d; i++)
                if ((i & p) == r) { net[2 * pairs] = (uint16_t)i; net[2 * pairs + 1] = (uint16_t)(i + d); pairs++; }
            d = q - p; q /= 2; r = p;
        }
    }
    int64_t r = has_avx2()
        ? run_avx2(frames, valid, offset, weight, n, count, method, kappa, mad_scale, model, net,
                   pairs, strong, strong_kappa, buf, out)
        : run_sse(frames, valid, offset, weight, n, count, method, kappa, mad_scale, model, net,
                  pairs, strong, strong_kappa, buf, out);
    free(buf); free(net);
    return r;
}

API void st_encode(const float *in, int64_t count, float scale, float add, uint16_t *out)
{
    if (has_avx2()) encode_avx2(in, count, scale, add, out);
    else encode_sse(in, count, scale, add, out);
}

API int64_t st_prepare(const uint16_t *raw, int64_t stride, const float *dark, const float *flat, int64_t h,
                       int64_t w, int64_t y0, int64_t y1, const float *black, const float *mul, int hot,
                       float med, float sigma, float clip, float *out)
{
    float *buf = malloc((size_t)(4 * (w + 4)) * sizeof *buf);
    if (!buf) return -2;
    int64_t r = has_avx2()
        ? prepare_avx2(raw, stride, dark, flat, h, w, y0, y1, black, mul, hot, med, sigma, clip, buf, out)
        : prepare_sse(raw, stride, dark, flat, h, w, y0, y1, black, mul, hot, med, sigma, clip, buf, out);
    free(buf);
    return r;
}

API int st_green(const float *m, float *g, int64_t s, int64_t w, int64_t y0, int64_t y1, int phase, float eps)
{
    float *buf = malloc((size_t)(2 * s + 8) * sizeof *buf);
    if (!buf) return -2;
    if (has_avx2()) green_avx2(m, g, s, w, y0, y1, phase, eps, buf);
    else green_sse(m, g, s, w, y0, y1, phase, eps, buf);
    free(buf);
    return 0;
}

API int st_colour(const float *m, const float *g, int64_t s, int64_t w, int64_t y0, int64_t y1, int red_y,
                  int red_x, const float *mat, float *out)
{
    float *buf = malloc((size_t)(4 * s) * sizeof *buf);
    if (!buf) return -2;
    if (has_avx2()) colour_avx2(m, g, s, w, y0, y1, red_y, red_x, mat, buf, out);
    else colour_sse(m, g, s, w, y0, y1, red_y, red_x, mat, buf, out);
    free(buf);
    return 0;
}

API void st_encode_plane(const float *in, int64_t w, int64_t y0, int64_t y1, const float *k, float scale,
                         float add, uint16_t *out)
{
    if (has_avx2()) encode_plane_avx2(in, w, y0, y1, k, scale, add, out);
    else encode_plane_sse(in, w, y0, y1, k, scale, add, out);
}
