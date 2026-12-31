// Own code, MIT License, no parts of Strata.
// ncx_flex.hpp - flexible expert pool (HIP): a fixed part, followed by 64 MiB blocks that can be given up and taken back.
// The fixed part consists of 1 GiB pieces (the last one 2 to 3 GiB, where prompt reading borrows its room): if the driver ever moves one of them to
// host RAM, that is 3 GiB at most and not the whole pool.
// Everything is in one address range. No expert crosses a block border (fit), because one copy must not span two mapped chunks.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace ncx {
struct FlexPool {
    static constexpr size_t B = (size_t)64 << 20, F = (size_t)1 << 30;
    uint8_t* base = nullptr;
    size_t fixed = 0, nmax = 0, nf = 0;  // nf: number of fixed pieces
    std::vector<hipMemGenericAllocationHandle_t> hf;
    size_t fend(size_t i) const { return i + 1 < nf ? (i + 1) * F : fixed; }
    std::vector<hipMemGenericAllocationHandle_t> h;
    hipMemAllocationProp prop = {};
    int dev = 0;
    bool on() const { return base != nullptr; }
    size_t mapped() const { return h.size(); }
    size_t end(size_t blocks) const { return fixed + blocks * B; }
    size_t fit(size_t off, size_t bytes) const {  // next position where `bytes` fit completely into one piece
        if (off < fixed) { const size_t e = fend(std::min(off / F, nf - 1)); return off + bytes <= e ? off : e; }
        const size_t o = (off - fixed) % B;
        return o + bytes <= B ? off : off + (B - o);
    }
    bool init(int d, size_t bytes, size_t blocks) {
        dev = d;
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = d;
        if (bytes <= (blocks + 4) * B) return false;
        nmax = blocks;
        fixed = (bytes / B - blocks) * B;
        void* p = nullptr;
        if (hipMemAddressReserve(&p, end(nmax), B, nullptr, 0) != hipSuccess || !p) return false;
        base = (uint8_t*)p;
        nf = fixed >= 4 * F ? fixed / F - 1 : 1;
        for (size_t i = 0; i < nf; ++i) {
            hipMemGenericAllocationHandle_t x = nullptr;
            if (!map(x, i * F, fend(i) - i * F)) { drop_all(); return false; }
            hf.push_back(x);
        }
        if (add(nmax) != nmax) { drop_all(); return false; }
        return true;
    }
    size_t add(size_t n) {
        size_t k = 0;
        for (; k < n && h.size() < nmax; ++k) {
            hipMemGenericAllocationHandle_t x = nullptr;
            if (!map(x, end(h.size()), B)) break;
            h.push_back(x);
        }
        return k;
    }
    void drop(size_t n) {  // only while the card is idle
        for (; n && !h.empty(); --n) {
            if (hipMemUnmap(base + end(h.size() - 1), B) != hipSuccess || hipMemRelease(h.back()) != hipSuccess) { std::fprintf(stderr, "[flex] release failed\n"); std::exit(5); }
            h.pop_back();
        }
    }
private:
    bool map(hipMemGenericAllocationHandle_t& x, size_t off, size_t bytes) {
        hipError_t e = hipMemCreate(&x, bytes, &prop, 0);
        if (e != hipSuccess) { std::fprintf(stderr, "[flex] could not get %zu MiB: %s\n", bytes >> 20, hipGetErrorString(e)); x = nullptr; return false; }
        hipMemAccessDesc a = {};
        a.location = prop.location;
        a.flags = hipMemAccessFlagsProtReadWrite;
        e = hipMemMap(base + off, bytes, 0, x, 0);
        if (e == hipSuccess && (e = hipMemSetAccess(base + off, bytes, &a, 1)) != hipSuccess) hipMemUnmap(base + off, bytes);
        if (e != hipSuccess) { std::fprintf(stderr, "[flex] mapping: %s\n", hipGetErrorString(e)); hipMemRelease(x); x = nullptr; return false; }
        return true;
    }
    void drop_all() {
        drop(h.size());
        for (size_t i = 0; i < hf.size(); ++i) { hipMemUnmap(base + i * F, fend(i) - i * F); hipMemRelease(hf[i]); }
        hf.clear();
        if (base) hipMemAddressFree(base, end(nmax));
        base = nullptr;
        fixed = nmax = nf = 0;
    }
};
}  // namespace ncx
#endif
