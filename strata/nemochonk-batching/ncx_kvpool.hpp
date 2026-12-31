// Derived from Strata (https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// ncx_kvpool.hpp - shared KV memory for several conversations (HIP). All 2 MiB chunks are created at start, so the expert pool plans with
// the full size. Each conversation has a fixed address range per buffer for --ctx tokens, and chunks are mapped into it when needed.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <sys/resource.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace ncx {
struct KvPool {
    static constexpr size_t CHUNK = (size_t)2 << 20;
    static constexpr size_t SPARE = (size_t)256 << 20;  // this much VRAM stays free next to a picture as well; speech recognition grows by another ~130 MiB in long runs
    int dev = 0;
    std::vector<hipMemGenericAllocationHandle_t> free_;
    size_t base = 0;            // this many chunks always exist; more (total > base) were given up by the expert pool
    size_t total = 0, lent = 0;  // lent: chunks currently lent to other programs
    hipMemAllocationProp prop = {};
    char used_f[96] = "", total_f[96] = "";
    bool init(int d, size_t chunks, size_t most = 0) {
        dev = d;
        most = std::max(most, chunks);
        rlimit rl{};  // each chunk holds a file descriptor
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < most + 1024) { rl.rlim_cur = std::min<rlim_t>(rl.rlim_max, most + 1024); setrlimit(RLIMIT_NOFILE, &rl); }
        char bus[32] = "";
        if (hipDeviceGetPCIBusId(bus, sizeof bus, d) == hipSuccess) {
            for (char* c = bus; *c; ++c) if (*c >= 'A' && *c <= 'F') *c += 32;
            std::snprintf(used_f, sizeof used_f, "/sys/bus/pci/devices/%s/mem_info_vram_used", bus);
            std::snprintf(total_f, sizeof total_f, "/sys/bus/pci/devices/%s/mem_info_vram_total", bus);
        }
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = d;
        size_t gran = 0;
        if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0 || CHUNK % gran != 0) return false;
        free_.reserve(most);
        for (size_t i = 0; i < chunks; ++i) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, CHUNK, &prop, 0) != hipSuccess) { std::fprintf(stderr, "[kvpool] got only %zu of %zu chunks\n", i, chunks); return false; }
            free_.push_back(h);
        }
        total = base = chunks;
        return true;
    }
    // The pool grows by memory that the expert pool has just given up, and gives free chunks back
    size_t more(size_t n) {
        size_t k = 0;
        for (; k < n; ++k) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, CHUNK, &prop, 0) != hipSuccess) break;
            free_.push_back(h);
        }
        total += k;
        return k;
    }
    void less(size_t n) {
        for (; n && total > base && !free_.empty(); --n) {
            if (hipMemRelease(free_.back()) != hipSuccess) { std::fprintf(stderr, "[kvpool] hipMemRelease failed\n"); std::exit(5); }
            free_.pop_back();
            --total;
        }
    }
    // free VRAM as the driver sees it: includes Vulkan programs, hipMemGetInfo does not. false = not readable
    bool vram_free(size_t& out) const {
        unsigned long long u = 0, t = 0;
        bool ok = false;
        if (FILE* f = std::fopen(used_f, "r")) { ok = std::fscanf(f, "%llu", &u) == 1; std::fclose(f); }
        if (FILE* f = std::fopen(total_f, "r")) { ok = ok && std::fscanf(f, "%llu", &t) == 1; std::fclose(f); } else ok = false;
        out = ok && t > u ? (size_t)(t - u) : 0;
        return ok;
    }
    // Waits until the driver really has `want` bytes free. HIP reports released memory as free at once, the driver needs a few more ms. Allocating before that
    // makes it move mapped blocks to host RAM: wrong contents, and with large blocks the host runs out of memory (30 Dec 2026)
    bool settle(size_t want) const {
        size_t f = 0;
        for (int i = 0; i < 2500; ++i) {
            if (!vram_free(f)) { usleep(50000); return true; }  // not readable: fixed pause
            if (f >= want) return true;
            usleep(200);
        }
        std::fprintf(stderr, "[kvpool] after 500 ms the driver reports only %zu instead of %zu MiB free\n", f >> 20, want >> 20);
        return false;
    }
    // give n free chunks back to the system
    size_t lend(size_t n) {
        size_t k = 0;
        for (; k < n && !free_.empty(); ++k) {
            if (hipMemRelease(free_.back()) != hipSuccess) { std::fprintf(stderr, "[kvpool] hipMemRelease failed\n"); std::exit(5); }
            free_.pop_back();
            ++lent;
        }
        return k;
    }
    // take back at most n lent chunks, only from memory that is really free: otherwise the driver moves other programs to host RAM
    size_t reclaim(size_t n) {
        size_t f = 0, k = 0;
        if (!vram_free(f)) return 0;
        const size_t rest = SPARE;
        n = std::min({n, lent, f > rest ? (f - rest) / CHUNK : (size_t)0});
        for (; k < n; ++k) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, CHUNK, &prop, 0) != hipSuccess) break;
            free_.push_back(h);
            --lent;
        }
        return k;
    }
};
struct KvPoolBuf {
    uint8_t* base = nullptr;
    size_t bpt = 0, nmax = 0;
    std::vector<hipMemGenericAllocationHandle_t> h;
    bool reserve(size_t rows, size_t bytes_per_token) {
        bpt = bytes_per_token;
        nmax = chunks(rows);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, nmax * KvPool::CHUNK, 0, nullptr, 0) != hipSuccess) return false;
        base = (uint8_t*)p;
        return true;
    }
    size_t chunks(size_t rows) const { return (rows * bpt + KvPool::CHUNK - 1) / KvPool::CHUNK; }
    size_t missing(size_t rows) const { const size_t n = chunks(rows); return n > h.size() ? n - h.size() : 0; }
    bool grow(KvPool& P, size_t rows) {
        const size_t n = chunks(rows);
        if (n > nmax) return false;
        while (h.size() < n) {
            if (P.free_.empty()) return false;
            uint8_t* at = base + h.size() * KvPool::CHUNK;
            if (hipMemMap(at, KvPool::CHUNK, 0, P.free_.back(), 0) != hipSuccess) return false;
            hipMemAccessDesc acc = {};
            acc.location.type = hipMemLocationTypeDevice;
            acc.location.id = P.dev;
            acc.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(at, KvPool::CHUNK, &acc, 1) != hipSuccess) { hipMemUnmap(at, KvPool::CHUNK); return false; }
            h.push_back(P.free_.back());
            P.free_.pop_back();
        }
        return true;
    }
    // call only while the card is idle
    void shrink(KvPool& P, size_t rows) {
        const size_t n = chunks(rows);
        while (h.size() > n) {
            if (hipMemUnmap(base + (h.size() - 1) * KvPool::CHUNK, KvPool::CHUNK) != hipSuccess) { std::fprintf(stderr, "[kvpool] hipMemUnmap failed\n"); std::exit(5); }
            P.free_.push_back(h.back());
            h.pop_back();
        }
    }
};
}  // namespace ncx
#endif
