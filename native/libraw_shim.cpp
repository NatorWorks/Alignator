// Schmale C-Schnittstelle zu LibRaw für Systeme ohne fertiges rawpy-Paket (32 Bit).
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "libraw/libraw.h"
#ifdef _WIN32
#include <windows.h>
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct Info {
    int32_t raw_w, raw_h, top, left, w, h, flip, colors, bayer, white;
    int32_t pattern[4];
    int32_t mosaic; // 1: raw_image ist ein ungedrehtes Mosaik (Bayer oder X-Trans)
    float black[4], wb[4], cam_xyz[12], focal, aperture, shutter, iso, range[4];
    char cdesc[8], lens[128], make[64], model[64];
    int32_t time[6]; // Aufnahmezeit: Jahr, Monat, Tag, Stunde, Minute, Sekunde
};

// Schneidet Randspalten ohne Bild weg, wie es der Kamerahersteller in der Datei vorgibt. LibRaw verschiebt dabei das
// Farbmuster nicht mit, deshalb nur bei passendem Versatz.
static void trim(LibRaw *r)
{
    libraw_data_t &d = r->imgdata;
    const libraw_raw_inset_crop_t &c = d.sizes.raw_inset_crops[0];
    if (!d.rawdata.raw_image || d.rawdata.ioparams.fuji_width || d.idata.is_foveon) return;
    if (c.cleft == 0xffff || c.ctop == 0xffff || !c.cwidth || !c.cheight) return;
    if (c.cleft < d.sizes.left_margin || c.ctop < d.sizes.top_margin
        || c.cleft + c.cwidth > d.sizes.left_margin + d.sizes.width
        || c.ctop + c.cheight > d.sizes.top_margin + d.sizes.height) return;
    int x = c.cleft - d.sizes.left_margin, y = c.ctop - d.sizes.top_margin;
    int step = d.idata.filters == 9 ? 6 : d.idata.filters > 1000 ? 2 : 1;
    int black_y = d.color.cblack[4] ? d.color.cblack[4] : 1, black_x = d.color.cblack[5] ? d.color.cblack[5] : 1;
    if (x % step || y % step || y % black_y || x % black_x) return;
    if (step == 2 && r->COLOR(0, 0) != r->COLOR(y, x)) return; // Muster größer als 2x2
    r->adjust_to_raw_inset_crop(1, 0.9f);
}

API LibRaw *lr_open(const char *utf8, int *error)
{
    LibRaw *r = new (std::nothrow) LibRaw();
    if (!r) { *error = -1; return 0; }
#ifdef _WIN32
    wchar_t wide[32768];
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, wide, 32768);
    *error = r->open_file(wide);
#else
    *error = r->open_file(utf8);
#endif
    if (*error == LIBRAW_SUCCESS) *error = r->unpack();
    if (*error != LIBRAW_SUCCESS) { delete r; return 0; }
    trim(r);
    return r;
}
API void lr_close(LibRaw *r) { delete r; }
API const char *lr_version(void) { return LibRaw::version(); }
API const char *lr_error(int e) { return libraw_strerror(e); }

API void lr_info(LibRaw *r, Info *o)
{
    memset(o, 0, sizeof *o);
    libraw_data_t &d = r->imgdata;
    o->raw_w = d.sizes.raw_pitch / 2; o->raw_h = d.sizes.raw_height;
    o->top = d.sizes.top_margin; o->left = d.sizes.left_margin;
    o->w = d.sizes.width; o->h = d.sizes.height; o->flip = d.sizes.flip; o->colors = d.idata.colors;
    o->bayer = d.rawdata.raw_image && d.idata.filters > 1000 && d.sizes.pixel_aspect == 1
        && !d.color.as_shot_wb_applied; // schon weißabgeglichene Daten entwickelt LibRaw selbst
    o->mosaic = d.rawdata.raw_image && !d.rawdata.ioparams.fuji_width && !d.idata.is_foveon;
    if (!o->mosaic) o->bayer = 0;
    if (o->bayer) for (int i = 0; i < 4; i++) o->pattern[i] = r->COLOR(i / 2, i % 2);
    // manche Kameras haben ein Muster, das größer als 2x2 ist
    if (o->bayer) for (int y = 0; y < 8; y++) for (int x = 0; x < 2; x++)
        if (r->COLOR(y, x) != o->pattern[(y & 1) * 2 + (x & 1)]) o->bayer = 0;
    for (int c = 0; c < 4; c++) {
        o->black[c] = d.color.black + d.color.cblack[c];
        o->wb[c] = d.color.cam_mul[c];
        for (int k = 0; k < 3; k++) o->cam_xyz[c * 3 + k] = d.color.cam_xyz[c][k];
    }
    if (d.color.cblack[4] == 2 && d.color.cblack[5] == 2 && o->bayer)
        for (int i = 0; i < 4; i++) o->black[o->pattern[i]] += d.color.cblack[6 + i];
    o->white = d.color.maximum;
    o->focal = d.other.focal_len; o->aperture = d.other.aperture;
    o->shutter = d.other.shutter; o->iso = d.other.iso_speed;
    const libraw_makernotes_lens_t &m = d.lens.makernotes;
    o->range[0] = m.MinFocal > 0 ? m.MinFocal : d.lens.MinFocal;
    o->range[1] = m.MaxFocal > 0 ? m.MaxFocal : d.lens.MaxFocal;
    o->range[2] = m.MaxAp4MinFocal > 0 ? m.MaxAp4MinFocal : d.lens.MaxAp4MinFocal;
    o->range[3] = m.MaxAp4MaxFocal > 0 ? m.MaxAp4MaxFocal : d.lens.MaxAp4MaxFocal;
    memcpy(o->make, d.idata.make, 63); memcpy(o->model, d.idata.model, 63);
    memcpy(o->cdesc, d.idata.cdesc, 4);
    memcpy(o->lens, d.lens.Lens[0] ? d.lens.Lens : m.Lens, 127);
    time_t t = d.other.timestamp;
    if (const struct tm *z = t > 0 ? localtime(&t) : 0) {
        int32_t v[6] = {z->tm_year + 1900, z->tm_mon + 1, z->tm_mday, z->tm_hour, z->tm_min, z->tm_sec};
        memcpy(o->time, v, sizeof v);
    }
}
API uint16_t *lr_raw(LibRaw *r) { return r->imgdata.rawdata.raw_image; }

API libraw_processed_image_t *lr_process(LibRaw *r, int half, int flip, const float *wb, int *w, int *h, void **data,
                                        int *error)
{
    libraw_output_params_t &p = r->imgdata.params;
    p.gamm[0] = p.gamm[1] = 1; p.no_auto_bright = 1; p.output_bps = 16; p.use_camera_wb = !wb;
    if (wb) for (int i = 0; i < 4; i++) p.user_mul[i] = wb[i];
    p.output_color = 1; p.adjust_maximum_thr = 0; p.half_size = half; p.user_flip = flip;
    if (r->imgdata.idata.filters == 9) p.user_qual = 1; // X-Trans in einem statt drei Durchgängen
    *error = r->dcraw_process();
    if (*error != LIBRAW_SUCCESS) return 0;
    libraw_processed_image_t *m = r->dcraw_make_mem_image(error);
    if (m && m->colors != 3) { LibRaw::dcraw_clear_mem(m); *error = LIBRAW_FILE_UNSUPPORTED; return 0; }
    if (m) { *w = m->width; *h = m->height; *data = m->data; }
    return m;
}
API void lr_free(libraw_processed_image_t *m) { LibRaw::dcraw_clear_mem(m); }

#if defined(__linux__)
// Die statisch eingebundene libstdc++ verlangt diese Funktion erst seit glibc 2.38
#include <stdlib.h>
#include <unistd.h>
extern "C" __attribute__((visibility("hidden"))) unsigned int arc4random(void) // erst ab glibc 2.36
{
    unsigned int v = 0;
    return getentropy(&v, sizeof v) ? 4u : v;
}
extern "C" __attribute__((visibility("hidden"))) unsigned long __isoc23_strtoul(const char *s, char **e, int b)
{
    return strtoul(s, e, b);
}
#endif
