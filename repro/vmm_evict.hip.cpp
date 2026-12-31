// vmm_evict <wait 0|1> <rounds> <load 0|1>: fills the card with mapped 128 MiB blocks (hipMemCreate/hipMemMap), releases 1 GiB of them and at once allocates 1200 MiB with hipMalloc.
// Measures eviction to host RAM (mem_info_gtt_used) and checks the contents of all other blocks. load=1: the card keeps writing to them meanwhile.
// hipcc -O2 --offload-arch=gfx1201 vmm_evict.hip.cpp -o vmm_evict
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define C(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
static long sys(const char* f) { char p[128]; std::snprintf(p, 128, "/sys/class/drm/card0/device/%s", f); FILE* h = fopen(p, "r"); long v = 0; if (h) { if (fscanf(h, "%ld", &v) != 1) v = 0; fclose(h); } return v >> 20; }
int main(int c, char** v) {
    const int wait = atoi(v[1]), R = atoi(v[2]), load = atoi(v[3]); constexpr size_t M = 1u << 20, B = 128 * M; setvbuf(stdout, nullptr, _IOLBF, 0);
    C(hipSetDevice(0)); hipStream_t s, s2; C(hipStreamCreate(&s)); C(hipStreamCreate(&s2));
    hipMemAllocationProp p{}; p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice;
    hipMemAccessDesc d{}; d.location = p.location; d.flags = hipMemAccessFlagsProtReadWrite;
    void* va; const size_t nmax = 260, k = 8; C(hipMemAddressReserve(&va, nmax * B, B, nullptr, 0)); std::vector<hipMemGenericAllocationHandle_t> h;
    auto at = [&](size_t i) { return (char*)va + i * B; };
    auto map = [&]() { size_t i = h.size(); hipMemGenericAllocationHandle_t x; C(hipMemCreate(&x, B, &p, 0)); C(hipMemMap(at(i), B, 0, x, 0)); C(hipMemSetAccess(at(i), B, &d, 1)); h.push_back(x); };
    const long tot = sys("mem_info_vram_total"); while (tot - sys("mem_info_vram_used") > 600 && h.size() < nmax) map();
    unsigned *host; C(hipHostMalloc((void**)&host, B, 0)); const size_t keep = h.size() - k;
    std::printf("card: %ld of %ld MiB used, %zu blocks, GTT %ld MiB\n", sys("mem_info_vram_used"), tot, h.size(), sys("mem_info_gtt_used"));
    long gmax = 0, wrong = 0, blocks = 0; int evicted = 0, failed = 0; std::atomic<bool> stop{false}; std::atomic<long> peak{0};
    std::thread w([&]() { while (!stop) { long g = sys("mem_info_gtt_used"); if (g > peak) peak = g; usleep(300); } });
    for (int r = 0; r < R; ++r) {
        auto pat = [&](size_t i) { return (int)(0x01010101u * (unsigned)(1 + (i * 7 + r * 13) % 250)); };
        for (size_t i = 0; i < h.size(); ++i) C(hipMemsetD32Async((hipDeviceptr_t)at(i), load ? 0 : pat(i), B / 4, s)); C(hipStreamSynchronize(s));
        peak = 0; const long u0 = sys("mem_info_vram_used");
        if (load) for (int q = 0; q < 3; ++q) for (size_t i = 0; i < keep; ++i) C(hipMemsetD32Async((hipDeviceptr_t)at(i), q < 2 ? q + 5 : pat(i), B / 4, s2));  // keeps running during release and allocation
        for (size_t i = 0; i < k; ++i) { C(hipMemUnmap(at(h.size() - 1), B)); C(hipMemRelease(h.back())); h.pop_back(); }
        if (wait) { const double q = now(); while (sys("mem_info_vram_used") > u0 - (long)(k * B / M) + 32 && now() - q < 2) usleep(200); }
        void* x = nullptr; if (hipMalloc(&x, 1200 * M) != hipSuccess) { ++failed; x = nullptr; } else { C(hipMemsetAsync(x, 7, 1200 * M, s)); C(hipStreamSynchronize(s)); }
        C(hipStreamSynchronize(s2)); usleep(2000); if (peak > 100) ++evicted; gmax = std::max(gmax, (long)peak);
        for (size_t i = 0; i < keep; ++i) { C(hipMemcpy(host, at(i), B, hipMemcpyDeviceToHost)); size_t f = 0; for (size_t j = 0; j < B / 4; j += 16) f += host[j] != (unsigned)pat(i); if (f) { ++blocks; wrong += (long)(f * 64 / 1024); if (blocks <= 4) std::printf("round %d block %zu: %zu KiB wrong, e.g. %08x instead of %08x\n", r, i, f * 64 / 1024, host[0], pat(i)); } }
        const long u1 = sys("mem_info_vram_used"); if (x) C(hipFree(x)); { const double q = now(); while (sys("mem_info_vram_used") > u1 - 1150 && now() - q < 1) usleep(200); }
        while (h.size() < keep + k) map();
    }
    stop = true; w.join();
    std::printf("END wait=%d load=%d: %d rounds, eviction in %d (GTT max %ld MiB), %d failed allocations, %ld blocks with wrong contents (%ld KiB)\n", wait, load, R, evicted, gmax, failed, blocks, wrong);
}
