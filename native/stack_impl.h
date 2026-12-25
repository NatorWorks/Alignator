/* Wird zweimal übersetzt (SSE4.1 und AVX2). FN(name) hängt die Variante an. */

/* Batcher-Sortiernetz: sortiert je Spur n Werte, LANES Spuren gleichzeitig. */
TARGET static void FN(sort)(uint32_t *restrict v, const uint16_t *net, int pairs)
{
    for (int p = 0; p < pairs; p++) {
        uint32_t *restrict a = v + (size_t)net[2 * p] * LANES;
        uint32_t *restrict b = v + (size_t)net[2 * p + 1] * LANES;
        for (int l = 0; l < LANES; l++) {
            uint32_t x = a[l], y = b[l];
            a[l] = x < y ? x : y;
            b[l] = x < y ? y : x;
        }
    }
}

TARGET static int64_t FN(run)(const uint16_t *const *frames, const uint8_t *const *valid,
                              const int32_t *offset, const float *weight, int n, int64_t count,
                              int method, float kappa, float mad_scale, const float *model,
                              const uint16_t *net, int pairs, uint8_t *const *strong,
                              float strong_kappa, uint32_t *buf, float *out)
{
    int64_t rejected = 0;
    for (int64_t start = 0; start < count; start += LANES) {
        int lanes = count - start < LANES ? (int)(count - start) : LANES;
        for (int c = 0; c < 3; c++) {
            float sum[LANES] = {0}, wsum[LANES] = {0};
            int32_t missing = 0;
            uint8_t quick[LANES] = {0};
            for (int i = 0; i < n; i++) {
                const uint16_t *src = frames[i] + 3 * start + c;
                const uint8_t *ok = valid[i] + start;
                int32_t off = offset[3 * i + c];
                uint32_t *row = buf + (size_t)i * LANES;
                float wi = weight[i];
                for (int l = 0; l < lanes; l++) {
                    int32_t x = (int32_t)src[3 * l] + off;
                    x = x < 0 ? 0 : x > 65534 ? 65534 : x;
                    row[l] = ok[l] ? ((uint32_t)x << 16) | (uint32_t)i : 0xFFFFFFFFu;
                    missing |= !ok[l];
                    sum[l] += wi * (float)x;
                    wsum[l] += wi;
                }
                for (int l = lanes; l < LANES; l++) row[l] = 0xFFFFFFFFu;
            }
            if (method != 0) FN(sort)(buf, net, pairs);
            if (!missing && (method == 0 || (method == 2 && n > 2))) {
                /* Schnellweg: liegt alles innerhalb der Grenze des Rauschmodells, kann nichts
                   verworfen werden (die wirkliche Grenze ist nie enger) */
                const uint32_t *first = buf, *last = buf + (size_t)(n - 1) * LANES;
                const uint32_t *m0 = buf + (size_t)((n - 1) / 2) * LANES, *m1 = buf + (size_t)(n / 2) * LANES;
                float a = model[2 * c], b = model[2 * c + 1], k2 = kappa * kappa;
                for (int l = 0; l < lanes; l++) {
                    float med = 0.5f * ((float)(int32_t)(m0[l] >> 16) + (float)(int32_t)(m1[l] >> 16));
                    float up = (float)(int32_t)(last[l] >> 16) - med, dn = med - (float)(int32_t)(first[l] >> 16);
                    float var = a + b * med;
                    var = k2 * (var > 1.0f ? var : 1.0f);
                    quick[l] = method == 0 || ((up * up <= var) & (dn * dn <= var));
                }
                if (out) for (int l = 0; l < lanes; l++) if (quick[l]) out[3 * (start + l) + c] = sum[l] / wsum[l];
            }
            for (int l = 0; l < lanes; l++) {
                if (quick[l]) continue;
                float vals[MAXN];
                uint16_t idx[MAXN];
                int m = 0;
                for (int i = 0; i < n; i++) {
                    uint32_t x = buf[(size_t)i * LANES + l];
                    if (x == 0xFFFFFFFFu) continue;
                    vals[m] = (float)(x >> 16);
                    idx[m++] = (uint16_t)(x & 0xFFFF);
                }
                float *dst = out ? out + 3 * (start + l) + c : 0;
                if (!m) { if (dst) *dst = NAN; continue; }
                int lo = 0, hi = m; /* behaltener Bereich [lo, hi) */
                if (method == 1) {
                    if (dst) *dst = 0.5f * (vals[(m - 1) / 2] + vals[m / 2]);
                    continue;
                }
                if (method == 2 && m > 2) {
                    for (int it = 0; it < 4; it++) {
                        int k = hi - lo;
                        if (k < 3) break;
                        float med = 0.5f * (vals[lo + (k - 1) / 2] + vals[lo + k / 2]);
                        /* MAD: die k/2+1 kleinsten Abstände von der Mitte nach außen */
                        int a = lo + (k - 1) / 2, b = a + 1;
                        float d = 0, prev = 0;
                        for (int s = 0; s < k / 2 + 1; s++) {
                            float da = a >= lo ? med - vals[a] : 1e9f;
                            float db = b < hi ? vals[b] - med : 1e9f;
                            prev = d;
                            if (da <= db) { d = da; a--; } else { d = db; b++; }
                        }
                        float mad = (k & 1) ? d : 0.5f * (d + prev);
                        float var = model[2 * c] + model[2 * c + 1] * med;
                        float sig = sqrtf(var > 1.0f ? var : 1.0f);
                        if (mad * mad_scale > sig) sig = mad * mad_scale;
                        if (it == 0 && strong) {
                            float lim = med + strong_kappa * sig;
                            for (int s = hi - 1; s >= lo && vals[s] > lim; s--)
                                strong[idx[s]][start + l] = 1;
                        }
                        float low = med - kappa * sig, high = med + kappa * sig;
                        int nl = lo, nh = hi;
                        while (nl < nh && vals[nl] < low) nl++;
                        while (nh > nl && vals[nh - 1] > high) nh--;
                        if (nl == lo && nh == hi) break;
                        lo = nl; hi = nh;
                    }
                    rejected += m - (hi - lo);
                }
                if (dst) {
                    float s = 0, w = 0;
                    for (int i = lo; i < hi; i++) { float q = weight[idx[i]]; s += q * vals[i]; w += q; }
                    *dst = s / w;
                }
            }
        }
    }
    return rejected;
}

TARGET static void FN(encode)(const float *restrict in, int64_t count, float scale, float add,
                              uint16_t *restrict out)
{
    for (int64_t i = 0; i < count; i++) {
        float x = in[i] * scale + add + 0.5f;
        x = x > 0.0f ? x : 0.0f; /* fängt auch NaN ab */
        x = x < 65534.0f ? x : 65534.0f;
        out[i] = (uint16_t)(int32_t)x;
    }
}
