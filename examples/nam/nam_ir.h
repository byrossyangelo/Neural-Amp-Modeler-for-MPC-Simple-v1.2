// Cabinet impulse responses for the NAM plugin: WAV reader, IR preparation
// (trim, resample to the host rate, cap the length, level-match) and a
// real-time FIR convolver. No dependencies.
//
// The convolver is direct (time-domain), written with GCC vector types like the
// model kernel, and the IR is capped at kMaxTaps (2048 taps = 46 ms at 44.1 kHz,
// enough for a guitar cab) so its cost stays predictable on the unit.
#pragma once
#include "nam_resampler.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nam {

// ---- WAV reader: PCM 8/16/24/32, float 32/64, any channel count (first channel is used) ----
inline bool readWav(const unsigned char* d, size_t n, std::vector<float>& out, double& sr, std::string& err) {
    auto u16 = [&](size_t o) { return (unsigned)(d[o] | (d[o + 1] << 8)); };
    auto u32 = [&](size_t o) { return (uint32_t)d[o] | ((uint32_t)d[o + 1] << 8) | ((uint32_t)d[o + 2] << 16) | ((uint32_t)d[o + 3] << 24); };
    if (n < 44 || std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) { err = "not a WAV file"; return false; }
    unsigned fmt = 0, ch = 0, bits = 0; uint32_t rate = 0;
    size_t dataOff = 0, dataLen = 0; bool haveFmt = false;
    for (size_t p = 12; p + 8 <= n;) {
        const uint32_t sz = u32(p + 4); const size_t body = p + 8;
        if (!std::memcmp(d + p, "fmt ", 4) && body + 16 <= n) {
            fmt = u16(body); ch = u16(body + 2); rate = u32(body + 4); bits = u16(body + 14); haveFmt = true;
            if (fmt == 0xFFFE && sz >= 26 && body + 26 <= n) fmt = u16(body + 24);       // WAVE_FORMAT_EXTENSIBLE: sub-format
        } else if (!std::memcmp(d + p, "data", 4)) {
            dataOff = body; dataLen = std::min<size_t>(sz, n - body); break;
        }
        p = body + sz + (sz & 1);
    }
    if (!haveFmt || !dataOff) { err = "WAV has no audio"; return false; }
    if (ch < 1 || rate < 1000 || rate > 400000) { err = "bad WAV header"; return false; }
    const unsigned bytes = bits / 8; const bool isFloat = fmt == 3;
    if (!((fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) || (isFloat && (bits == 32 || bits == 64)))) { err = "WAV format not supported"; return false; }
    const size_t frames = dataLen / ((size_t)bytes * ch);
    if (frames < 2) { err = "WAV is empty"; return false; }
    out.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        const unsigned char* s = d + dataOff + i * bytes * ch;
        float v;
        if (isFloat) { if (bits == 32) { float f; std::memcpy(&f, s, 4); v = f; } else { double f; std::memcpy(&f, s, 8); v = (float)f; } }
        else if (bits == 8) v = ((int)s[0] - 128) / 128.0f;
        else if (bits == 16) v = (int16_t)(s[0] | (s[1] << 8)) / 32768.0f;
        else if (bits == 24) v = (((int32_t)((uint32_t)s[0] << 8 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 24)) >> 8) / 8388608.0f;
        else v = (int32_t)((uint32_t)s[0] | (uint32_t)s[1] << 8 | (uint32_t)s[2] << 16 | (uint32_t)s[3] << 24) / 2147483648.0f;
        out[i] = std::isfinite(v) ? v : 0.0f;
    }
    sr = rate;
    return true;
}

constexpr int kMaxTaps = 2048;

// Raw IR samples at fileSr -> taps at hostSr: leading silence trimmed, resampled,
// capped with a fade-out, and scaled so the 100 Hz..5 kHz band keeps about unity gain.
inline std::vector<float> prepareIr(std::vector<float> x, double fileSr, double hostSr) {
    float peak = 0; for (float v : x) peak = std::max(peak, std::fabs(v));
    if (peak <= 0) return {};
    size_t first = 0; while (first + 1 < x.size() && std::fabs(x[first]) < 0.002f * peak) ++first;
    x.erase(x.begin(), x.begin() + (long)first);
    if (x.size() > 65536) x.resize(65536);                         // only the first 1.3 s can matter (we keep 46 ms)
    std::vector<float> h;
    if (std::fabs(fileSr - hostSr) > 0.5) {
        Resampler r; r.init(fileSr, hostSr, 512);
        const size_t want = (size_t)std::ceil((double)x.size() * hostSr / fileSr);
        const size_t skip = (size_t)std::ceil(Resampler::kHalf * hostSr / fileSr);   // its own delay
        std::vector<float> in = x; in.resize(x.size() + 4 * Resampler::kHalf, 0.0f);  // flush the tail
        std::vector<float> o(512 + 16);
        std::vector<float> all;
        for (size_t s = 0; s < in.size(); s += 512) {
            const int m = (int)std::min<size_t>(512, in.size() - s);
            const int k = r.process(in.data() + s, m, o.data(), (int)o.size());
            all.insert(all.end(), o.begin(), o.begin() + k);
        }
        if (all.size() > skip) h.assign(all.begin() + (long)skip, all.begin() + (long)std::min(all.size(), skip + want));
    } else h = x;
    if (h.empty()) return {};
    if ((int)h.size() > kMaxTaps) h.resize(kMaxTaps);
    const int fade = std::min<int>((int)h.size() / 4, 256);
    for (int i = 0; i < fade; ++i) h[h.size() - 1 - (size_t)i] *= 0.5f * (1.0f - std::cos(M_PI * (i + 0.5) / fade)) ;
    // level: mean |H(f)| over 16 log-spaced frequencies, 100 Hz .. 5 kHz
    double acc = 0;
    for (int q = 0; q < 16; ++q) {
        const double f = 100.0 * std::pow(50.0, q / 15.0), w = 2 * M_PI * f / hostSr;
        double re = 0, im = 0; for (size_t i = 0; i < h.size(); ++i) { re += h[i] * std::cos(w * (double)i); im -= h[i] * std::sin(w * (double)i); }
        acc += re * re + im * im;
    }
    const double rms = std::sqrt(acc / 16);
    if (rms > 1e-9) { const float g = (float)(1.0 / rms); for (auto& v : h) v *= g; }
    return h;
}

// ---- real-time FIR: y[t] = sum_k h[k] x[t-k] ----
typedef float v4i __attribute__((vector_size(16), aligned(4)));
class Fir {
public:
    static constexpr int kMaxChunk = 256;
    void init(const std::vector<float>& taps) {
        h_ = taps; L_ = (int)h_.size();
        buf_.assign((size_t)(std::max(L_, 1) - 1 + kMaxChunk + 32), 0.0f);
        tmp_.assign(kMaxChunk + 32, 0.0f);
    }
    bool active() const { return L_ > 0; }
    // n <= kMaxChunk. in may equal out.
    void process(const float* in, float* out, int n) {
        if (L_ == 0) { if (in != out) std::memcpy(out, in, sizeof(float) * (size_t)n); return; }
        const int hist = L_ - 1, np = (n + 15) & ~15;
        std::memcpy(buf_.data() + hist, in, sizeof(float) * (size_t)n);
        for (int t0 = 0; t0 < np; t0 += 16) {
            v4i a0 = {}, a1 = {}, a2 = {}, a3 = {};
            const float* x = buf_.data() + hist + t0;
            for (int k = 0; k < L_; ++k) {
                const float hv = h_[(size_t)k]; const v4i w = { hv, hv, hv, hv };
                const float* s = x - k;
                a0 += w * *reinterpret_cast<const v4i*>(s);      a1 += w * *reinterpret_cast<const v4i*>(s + 4);
                a2 += w * *reinterpret_cast<const v4i*>(s + 8);  a3 += w * *reinterpret_cast<const v4i*>(s + 12);
            }
            float* d = tmp_.data() + t0;
            *reinterpret_cast<v4i*>(d) = a0; *reinterpret_cast<v4i*>(d + 4) = a1; *reinterpret_cast<v4i*>(d + 8) = a2; *reinterpret_cast<v4i*>(d + 12) = a3;
        }
        std::memcpy(out, tmp_.data(), sizeof(float) * (size_t)n);
        if (hist > 0) std::memmove(buf_.data(), buf_.data() + n, sizeof(float) * (size_t)hist);
    }
private:
    int L_ = 0; std::vector<float> h_, buf_, tmp_;
};

} // namespace nam
