/* RAW-Vorbereitung und Demosaicing, zeilenweise parallel aufrufbar. */

/* Eine kalibrierte Zeile (Schwarzwert und Dark abgezogen) mit 2 Spiegelpixeln je Seite. */
TARGET static void FN(line)(const uint16_t *raw, ptrdiff_t stride, const float *dark, int64_t h, int64_t w,
                            int64_t y, const float *black, float *restrict out)
{
    if (y < 0) y = -y;
    if (y >= h) y = 2 * h - 2 - y;
    const uint16_t *src = raw + y * stride;
    float b0 = black[(y & 1) * 2], b1 = black[(y & 1) * 2 + 1];
    for (int64_t x = 0; x + 1 < w; x += 2) {
        out[x + 2] = (float)src[x] - b0;
        out[x + 3] = (float)src[x + 1] - b1;
    }
    if (w & 1) out[w + 1] = (float)src[w - 1] - b0;
    if (dark) {
        const float *d = dark + y * w;
        for (int64_t x = 0; x < w; x++) out[x + 2] -= d[x];
    }
    out[0] = out[4]; out[1] = out[3];
    out[w + 2] = out[w]; out[w + 3] = out[w - 1];
}

TARGET static int64_t FN(prepare)(const uint16_t *raw, ptrdiff_t stride, const float *dark, const float *flat,
                                  int64_t h, int64_t w, int64_t y0, int64_t y1, const float *black,
                                  const float *mul, int hot, float med, float sigma, float clip,
                                  float *buf, float *out)
{
    int64_t fixed = 0, lw = w + 4;
    float *up = buf, *mid = buf + lw, *down = buf + 2 * lw, *hi = buf + 3 * lw;
    for (int64_t y = y0; y < y1; y++) {
        FN(line)(raw, stride, dark, h, w, y, black, mid);
        float *dst = out + y * w;
        const float *restrict c = mid + 2;
        if (hot) {
            FN(line)(raw, stride, dark, h, w, y - 2, black, up);
            FN(line)(raw, stride, dark, h, w, y + 2, black, down);
            const float *restrict u = up + 2, *restrict d = down + 2;
            for (int64_t x = 0; x < w; x++) {
                float a = u[x - 2] > u[x] ? u[x - 2] : u[x];
                float b = u[x + 2] > d[x - 2] ? u[x + 2] : d[x - 2];
                float e = d[x] > d[x + 2] ? d[x] : d[x + 2];
                float f = c[x - 2] > c[x + 2] ? c[x - 2] : c[x + 2];
                a = a > b ? a : b; e = e > f ? e : f;
                hi[x] = a > e ? a : e;
            }
            for (int64_t x = 0; x < w; x++) {
                float v = c[x], over = hi[x] - med;
                if (v - hi[x] > 8 * sigma && v - med > 3 * (over > sigma ? over : sigma)) {
                    float n[8] = {u[x - 2], u[x], u[x + 2], c[x - 2], c[x + 2], d[x - 2], d[x], d[x + 2]};
                    for (int i = 1; i < 8; i++) {
                        float t = n[i]; int j = i;
                        while (j && n[j - 1] > t) { n[j] = n[j - 1]; j--; }
                        n[j] = t;
                    }
                    dst[x] = 0.5f * (n[3] + n[4]);
                    fixed++;
                } else dst[x] = v;
            }
        } else for (int64_t x = 0; x < w; x++) dst[x] = c[x];
        if (flat) {
            const float *f = flat + y * w;
            for (int64_t x = 0; x < w; x++) dst[x] /= f[x];
        }
        float m0 = mul[(y & 1) * 2], m1 = mul[(y & 1) * 2 + 1];
        for (int64_t x = 0; x + 1 < w; x += 2) {
            float a = dst[x] * m0, b = dst[x + 1] * m1;
            dst[x] = a < clip ? a : clip;
            dst[x + 1] = b < clip ? b : clip;
        }
        if (w & 1) { float a = dst[w - 1] * m0; dst[w - 1] = a < clip ? a : clip; }
    }
    return fixed;
}

#define AB(x) ((x) < 0 ? -(x) : (x))
/* Grün an allen Pixeln. m und g sind ringsum um PAD Pixel erweitert (Zeilenbreite s). */
TARGET static void FN(green)(const float *restrict m, float *restrict g, ptrdiff_t s, int64_t w, int64_t y0,
                             int64_t y1, int green_phase, float eps, float *restrict buf)
{
    float *restrict dh = buf, *restrict dv = buf + s;
    for (int64_t y = y0; y < y1; y++) {
        const float *restrict p = m + (y + PAD) * s + PAD;
        float *restrict o = g + (y + PAD) * s + PAD;
        for (int64_t x = -2; x < w + 2; x++) {
            /* Gradienten über drei Zeilen/Spalten gemittelt: im Rauschen stabil */
            float h0 = p[x - 1] - p[x + 1], h1 = p[x - s - 1] - p[x - s + 1], h2 = p[x + s - 1] - p[x + s + 1];
            float v0 = p[x - s] - p[x + s], v1 = p[x - s - 1] - p[x + s - 1], v2 = p[x - s + 1] - p[x + s + 1];
            float lh = 2 * p[x] - p[x - 2] - p[x + 2], lv = 2 * p[x] - p[x - 2 * s] - p[x + 2 * s];
            dh[x + 2] = AB(h0) + 0.5f * (AB(h1) + AB(h2)) + AB(lh);
            dv[x + 2] = AB(v0) + 0.5f * (AB(v1) + AB(v2)) + AB(lv);
        }
        for (int64_t x = 0; x < w; x++) {
            float a = eps + dh[x + 1] + 2 * dh[x + 2] + dh[x + 3];
            float b = eps + dv[x + 1] + 2 * dv[x + 2] + dv[x + 3];
            float wh = b * b, wv = a * a;
            wh *= wh; wv *= wv;
            float gh = 0.5f * (p[x - 1] + p[x + 1]) + 0.25f * (2 * p[x] - p[x - 2] - p[x + 2]);
            float gv = 0.5f * (p[x - s] + p[x + s]) + 0.25f * (2 * p[x] - p[x - 2 * s] - p[x + 2 * s]);
            o[x] = (wh * gh + wv * gv) / (wh + wv);
        }
        for (int64_t x = (y + green_phase) & 1; x < w; x += 2) o[x] = p[x];
    }
}

/* Rot/Blau über Farbdifferenzen zu Grün, danach Farbmatrix. red_y/red_x: Lage von Rot. */
TARGET static void FN(colour)(const float *restrict m, const float *restrict g, ptrdiff_t s, int64_t w,
                              int64_t y0, int64_t y1, int red_y, int red_x, const float *mat,
                              float *restrict buf, float *restrict out)
{
    float *restrict own = buf, *restrict cross = buf + s, *restrict hor = buf + 2 * s, *restrict ver = buf + 3 * s;
    for (int64_t y = y0; y < y1; y++) {
        const float *restrict p = m + (y + PAD) * s + PAD, *restrict q = g + (y + PAD) * s + PAD;
        for (int64_t x = 0; x < w; x++) {
            own[x] = p[x] - q[x];
            cross[x] = 0.25f * ((p[x - s - 1] - q[x - s - 1]) + (p[x - s + 1] - q[x - s + 1])
                              + (p[x + s - 1] - q[x + s - 1]) + (p[x + s + 1] - q[x + s + 1]));
            hor[x] = 0.5f * ((p[x - 1] - q[x - 1]) + (p[x + 1] - q[x + 1]));
            ver[x] = 0.5f * ((p[x - s] - q[x - s]) + (p[x + s] - q[x + s]));
        }
        int red_row = (y & 1) == red_y;       /* Zeile mit Rot, sonst mit Blau */
        int nong = red_row ? red_x : 1 - red_x; /* Spaltenlage der Farbpixel in dieser Zeile */
        float *restrict dst = out + 3 * w * y;
        for (int k = 0; k < 2; k++) {
            int colour = k == nong;
            const float *restrict same = colour ? own : hor, *restrict other = colour ? cross : ver;
            const float *restrict dr = red_row ? same : other, *restrict db = red_row ? other : same;
            for (int64_t x = k; x < w; x += 2) {
                float G = q[x], R = G + dr[x], B = G + db[x];
                dst[3 * x] = mat[0] * R + mat[1] * G + mat[2] * B;
                dst[3 * x + 1] = mat[3] * R + mat[4] * G + mat[5] * B;
                dst[3 * x + 2] = mat[6] * R + mat[7] * G + mat[8] * B;
            }
        }
    }
}

/* Bild + Helligkeitsebene je Kanal (a + b*x + c*y) als uint16 ablegen */
TARGET static void FN(encode_plane)(const float *restrict in, int64_t w, int64_t y0, int64_t y1, const float *k,
                                    float scale, float add, uint16_t *restrict out)
{
    for (int64_t y = y0; y < y1; y++) {
        const float *restrict src = in + 3 * w * y;
        uint16_t *restrict dst = out + 3 * w * y;
        float r = (k[0] + k[2] * y) * scale + add + 0.5f, g = (k[3] + k[5] * y) * scale + add + 0.5f,
              b = (k[6] + k[8] * y) * scale + add + 0.5f;
        float kr = k[1] * scale, kg = k[4] * scale, kb = k[7] * scale;
        for (int64_t x = 0; x < w; x++) {
            float X = (float)(int32_t)x;
            float v0 = src[3 * x] * scale + r + kr * X, v1 = src[3 * x + 1] * scale + g + kg * X,
                  v2 = src[3 * x + 2] * scale + b + kb * X;
            v0 = v0 > 0.0f ? v0 : 0.0f; v0 = v0 < 65534.0f ? v0 : 65534.0f;
            v1 = v1 > 0.0f ? v1 : 0.0f; v1 = v1 < 65534.0f ? v1 : 65534.0f;
            v2 = v2 > 0.0f ? v2 : 0.0f; v2 = v2 < 65534.0f ? v2 : 65534.0f;
            dst[3 * x] = (uint16_t)(int32_t)v0; dst[3 * x + 1] = (uint16_t)(int32_t)v1;
            dst[3 * x + 2] = (uint16_t)(int32_t)v2;
        }
    }
}
