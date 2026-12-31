// vram_release_lag <wait 0|1> <rounds>: releases 1 GiB of mapped blocks and allocates again. Does the driver's own counter show the free room at once?
// hipcc -O2 --offload-arch=gfx1201 vram_release_lag.hip.cpp -o vram_release_lag
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define C(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
static long sys(const char* f) { char p[128]; std::snprintf(p, 128, "/sys/class/drm/card0/device/%s", f); FILE* h = fopen(p, "r"); long v = 0; if (h) { if (fscanf(h, "%ld", &v) != 1) v = 0; fclose(h); } return v >> 20; }
int main(int c, char** v) {
    const int wait = atoi(v[1]), R = atoi(v[2]); constexpr size_t M = 1u << 20, B = 64 * M; setvbuf(stdout, nullptr, _IOLBF, 0);
    C(hipSetDevice(0)); hipStream_t s; C(hipStreamCreate(&s));
    hipMemAllocationProp p{}; p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice;
    hipMemAccessDesc d{}; d.location = p.location; d.flags = hipMemAccessFlagsProtReadWrite;
    void* va; const size_t n = 16; C(hipMemAddressReserve(&va, n * B, B, nullptr, 0)); std::vector<hipMemGenericAllocationHandle_t> h(n);
    auto map = [&](size_t i) { C(hipMemCreate(&h[i], B, &p, 0)); C(hipMemMap((char*)va + i * B, B, 0, h[i], 0)); C(hipMemSetAccess((char*)va + i * B, B, &d, 1)); };
    for (size_t i = 0; i < n; ++i) map(i);
    const long tot = sys("mem_info_vram_total"); std::vector<void*> fill;
    while (tot - sys("mem_info_vram_used") > 700) { void* x; if (hipMalloc(&x, 256 * M) != hipSuccess) break; C(hipMemsetAsync(x, 1, 256 * M, s)); fill.push_back(x); }  // small blocks, so that an eviction stays harmless
    C(hipStreamSynchronize(s)); std::printf("card: %ld of %ld MiB used, GTT %ld MiB\n", sys("mem_info_vram_used"), tot, sys("mem_info_gtt_used"));
    double maxlag = 0, sum = 0; long gmax = 0; int late = 0, failed = 0;
    for (int r = 0; r < R; ++r) {
        C(hipMemsetAsync(va, r, n * B, s)); C(hipStreamSynchronize(s));
        const long u0 = sys("mem_info_vram_used"); size_t f0, f1, t;  C(hipMemGetInfo(&f0, &t));
        for (size_t i = 0; i < n; ++i) { C(hipMemUnmap((char*)va + i * B, B)); C(hipMemRelease(h[i])); }
        C(hipMemGetInfo(&f1, &t)); const long u1 = sys("mem_info_vram_used"); const double t0 = now();
        auto lag = [&]() { while (sys("mem_info_vram_used") > u0 - (long)(n * 64) + 32 && now() - t0 < 2) usleep(100); return (now() - t0) * 1e3; };
        double l = 0; if (wait) { l = lag(); maxlag = std::max(maxlag, l); sum += l; }
        if (u0 - u1 < (long)n * 64 - 32) ++late;
        if (r < 3) std::printf("round %d: HIP reports +%zu MiB free, driver counter at once -%ld MiB%s\n", r, (f1 - f0) / M, u0 - u1, wait ? "" : " (not waiting)");
        void* x = nullptr; if (hipMalloc(&x, 1200 * M) != hipSuccess) ++failed; else { C(hipMemsetAsync(x, 7, 1200 * M, s)); C(hipStreamSynchronize(s)); }
        gmax = std::max(gmax, sys("mem_info_gtt_used")); if (x) C(hipFree(x));
        if (wait) { const double q = now(); while (sys("mem_info_vram_used") > u0 - (long)(n * 64) + 32 && now() - q < 2) usleep(100); }
        for (size_t i = 0; i < n; ++i) map(i);
        gmax = std::max(gmax, sys("mem_info_gtt_used"));
    }
    std::printf("END wait=%d: %d rounds, %d with a late release, delay mean %.1f max %.1f ms, %d failed allocations, GTT max %ld MiB\n", wait, R, late, sum / R, maxlag, failed, gmax);
}
