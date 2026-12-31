// alloc_size: how much VRAM does a small hipMalloc really take?
// hipcc -O2 --offload-arch=gfx1201 alloc_size.hip.cpp -o alloc_size
#include <hip/hip_runtime.h>
#include <cstdio>
#include <unistd.h>
static long used() { FILE* h = fopen("/sys/class/drm/card0/device/mem_info_vram_used", "r"); long v = 0; if (fscanf(h, "%ld", &v) != 1) v = 0; fclose(h); return v; }
int main() {
    hipSetDevice(0); void* w; hipMalloc(&w, 1 << 20); usleep(200000);
    for (size_t kb : {8, 100, 1000, 2100, 4300, 6300, 12500}) { long a = used(); void* p[100]; for (auto& x : p) hipMalloc(&x, kb << 10); usleep(50000); long b = used(); std::printf("%6zu KiB requested -> %7.0f KiB used per allocation\n", kb, (b - a) / 102400.0); for (auto& x : p) hipFree(x); usleep(50000); }
}
