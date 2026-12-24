// Satisfies pre-built libmtmd.a unity object's unused non-const overload references
// after mtmd_audio_fft / mtmd_audio_ifft switch to `const float * in`.
struct mtmd_audio_cache;
extern void mtmd_audio_fft(const mtmd_audio_cache & cache, const float * in, int N, float * out);
extern void mtmd_audio_ifft(const mtmd_audio_cache & cache, const float * in, int N, float * out);

void mtmd_audio_fft(const mtmd_audio_cache & cache, float * in, int N, float * out) {
    mtmd_audio_fft(cache, static_cast<const float *>(in), N, out);
}

void mtmd_audio_ifft(const mtmd_audio_cache & cache, float * in, int N, float * out) {
    mtmd_audio_ifft(cache, static_cast<const float *>(in), N, out);
}
