// Own code, MIT License, no parts of Strata.
// ncx_spill.hpp - conversations on the SSD (the tier behind host RAM). Files and bookkeeping only, no GPU code.
// Off unless NCX_SPILL_DIR is set. NCX_SPILL_GIB (20) is the budget, NCX_SPILL_HOURS (48) the longest time since the last use, NCX_SPILL_RESERVE_GIB (10)
// stay free on the drive. One file per conversation: header (tokens, pictures, checkpoints, checksums), then the data in pieces of 8 MiB.
// O_DIRECT with two buffers: neither the conversation nor the page cache takes up host RAM. Last use = modification time of the file.
// The fingerprint ties the files to engine binary, model and KV format; foreign and damaged files are deleted, never used.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
namespace ncx {
struct SpillImg { uint64_t hash = 0, bytes = 0, n_tokens = 0; };
struct SpillCk { uint64_t len = 0, n_img = 0, off = 0, bytes = 0; };  // off: position in the data
struct SpillEntry {
    std::string file, owner = "-";
    std::vector<int> toks;
    std::vector<SpillImg> imgs;
    std::vector<SpillCk> cks;
    std::vector<uint64_t> sums;
    int id = 0, prio = 9, prompt_len = 0;
    double hold_s = 0, last = 0;  // last: wall clock (time())
    uint64_t head_b = 0, data_b = 0;
    uint64_t disk() const { return head_b + ((data_b + 4095) & ~(uint64_t)4095); }
};
// part of the data: in host RAM (host) or on the card (dev + dev_off)
struct SpillPart { uint64_t off = 0, n = 0; uint8_t* host = nullptr; uint8_t* dev = nullptr; uint64_t dev_off = 0; };
struct Spill {
    static constexpr uint64_t PIECE = (uint64_t)8 << 20, PAGE = 4096;
    using Copy = std::function<void(uint8_t* dev, uint64_t dev_off, uint8_t* host, uint64_t n, bool to_dev)>;  // may be asynchronous
    using Sync = std::function<void()>;
    struct Head {
        char magic[8]; uint64_t fp, head_b, data_b, n_tok, n_img, n_ck, n_sum, body_sum;
        int64_t prompt_len, prio; double hold_s; char owner[128]; uint64_t head_sum;
    };
    std::string dir;
    std::vector<std::unique_ptr<SpillEntry>> list;
    uint64_t bytes = 0, quota = 0, reserve = 0, fp = 0;
    double keep_s = 0;
    int n_write = 0, n_back = 0, n_evict = 0, n_expired = 0, lock = -1;
    uint8_t* buf[2] = {nullptr, nullptr};  // PIECE bytes each, page-aligned; supplied by the caller
    double ms[3] = {0, 0, 0};              // last operation: GPU, checksum, waiting for the disk
    bool on() const { return lock >= 0; }
    static double tick() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

    static uint64_t sum(const void* p, size_t n, uint64_t seed = 0) {  // fast checksum against disk errors and truncated files, not against attackers
        const uint64_t A = 0x9E3779B185EBCA87ull, B = 0xC2B2AE3D27D4EB4Full;
        uint64_t h[4] = {seed + A + B, seed + B, seed, seed - A};
        const uint8_t* b = (const uint8_t*)p;
        auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        size_t i = 0;
        for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; ++k) { uint64_t w; std::memcpy(&w, b + i + 8 * k, 8); h[k] = rot(h[k] + w * B, 31) * A; }
        uint64_t r = rot(h[0], 1) + rot(h[1], 7) + rot(h[2], 12) + rot(h[3], 18) + n;
        for (; i < n; ++i) r = rot(r ^ (b[i] * A), 11) * B;
        r ^= r >> 33; r *= B; r ^= r >> 29; r *= A; r ^= r >> 32;
        return r;
    }
    static double env(const char* k, double d) { const char* v = std::getenv(k); const double x = v ? std::atof(v) : d; return std::isfinite(x) && x >= 0 ? x : d; }
    static bool rw(int fd, uint8_t* p, uint64_t n, uint64_t off, bool wr) {
        while (n) {
            const ssize_t k = wr ? pwrite(fd, p, n, (off_t)off) : pread(fd, p, n, (off_t)off);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) return false;
            p += k; off += (uint64_t)k; n -= (uint64_t)k;
        }
        return true;
    }
    std::string path(const std::string& f) const { return dir + "/" + f; }
    static bool ours(const std::string& f) {
        return f.size() == 22 && f.compare(16, 6, ".spill") == 0 && f.find_first_not_of("0123456789abcdef") == 16;
    }
    void close() { if (lock >= 0) ::close(lock); lock = -1; list.clear(); bytes = 0; }

    // take over the folder: create it, lock it, read the existing conversations. next_id keeps counting
    bool open(const std::string& d, uint64_t fingerprint, int& next_id) {
        dir = d; fp = fingerprint;
        quota = (uint64_t)(env("NCX_SPILL_GIB", 20) * 1073741824.0);
        reserve = (uint64_t)(env("NCX_SPILL_RESERVE_GIB", 10) * 1073741824.0);
        keep_s = env("NCX_SPILL_HOURS", 48) * 3600;
        struct stat st {};
        if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return bad("cannot be created");
        if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) return bad("is not ours");
        if ((st.st_mode & 077) && chmod(dir.c_str(), 0700) != 0) return bad("permissions cannot be restricted");
        lock = ::open(path("lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) { if (lock >= 0) ::close(lock); lock = -1; return bad("is already in use"); }
        DIR* dp = opendir(dir.c_str());
        if (!dp) { close(); return bad("is not readable"); }
        std::vector<std::string> names;
        while (dirent* de = readdir(dp)) names.push_back(de->d_name);
        closedir(dp);
        int gone = 0;
        for (auto& f : names) {
            if (f.size() == 26 && f.compare(22, 4, ".tmp") == 0 && ours(f.substr(0, 22))) { unlink(path(f).c_str()); continue; }
            if (!ours(f)) continue;
            std::unique_ptr<SpillEntry> e(new SpillEntry());
            e->file = f;
            if (!load_head(*e)) { unlink(path(f).c_str()); ++gone; continue; }
            e->id = ++next_id;
            bytes += e->disk();
            list.push_back(std::move(e));
        }
        if (gone) std::fprintf(stderr, "[spill] %d files do not match this engine or are damaged: deleted\n", gone);
        expire((double)std::time(nullptr));
        while (bytes > quota && !list.empty()) { size_t w = 0; for (size_t i = 1; i < list.size(); ++i) if (worth(*list[i], 0) > worth(*list[w], 0)) w = i; drop(w); ++n_evict; }
        return true;
    }
    bool bad(const char* why) { std::fprintf(stderr, "[spill] %s: %s - conversations stay in host RAM only\n", dir.c_str(), why); return false; }

    bool load_head(SpillEntry& e) {
        const int fd = ::open(path(e.file).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) return false;
        struct Shut { int fd; ~Shut() { ::close(fd); } } shut{fd};
        struct stat st {};
        Head h{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || !rw(fd, (uint8_t*)&h, sizeof h, 0, false)) return false;
        if (std::memcmp(h.magic, "NCXSPIL1", 8) != 0 || h.fp != fp || h.head_sum != sum(&h, offsetof(Head, head_sum))) return false;
        const uint64_t most = (uint64_t)1 << 24;
        if (h.n_tok > most || h.n_img > most || h.n_ck > 64 || h.n_sum > most || h.data_b > (uint64_t)1 << 40 || h.n_sum != (h.data_b + PIECE - 1) / PIECE) return false;
        const uint64_t body = body_b(h);
        if (h.head_b != ((sizeof h + body + PAGE - 1) & ~(PAGE - 1)) || (uint64_t)st.st_size != h.head_b + ((h.data_b + PAGE - 1) & ~(PAGE - 1))) return false;
        std::vector<uint8_t> b(body);
        if (!rw(fd, b.data(), body, sizeof h, false) || sum(b.data(), body) != h.body_sum) return false;
        const uint8_t* p = b.data();
        auto take = [&](auto& v, uint64_t n) { v.resize(n); if (n) std::memcpy(v.data(), p, n * sizeof v[0]); p += n * sizeof v[0]; };
        take(e.toks, h.n_tok); take(e.imgs, h.n_img); take(e.cks, h.n_ck); take(e.sums, h.n_sum);
        for (auto& c : e.cks) if (c.len > h.n_tok || c.n_img > h.n_img || c.off > h.data_b || c.bytes > h.data_b - c.off) return false;
        h.owner[sizeof h.owner - 1] = 0;
        e.owner = h.owner; e.prio = (int)h.prio; e.prompt_len = (int)h.prompt_len; e.hold_s = h.hold_s;
        e.head_b = h.head_b; e.data_b = h.data_b; e.last = (double)st.st_mtime;
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        return true;
    }
    static uint64_t body_b(const Head& h) { return h.n_tok * sizeof(int) + h.n_img * sizeof(SpillImg) + h.n_ck * sizeof(SpillCk) + h.n_sum * 8; }

    void drop(size_t i) { unlink(path(list[i]->file).c_str()); bytes -= list[i]->disk(); list.erase(list.begin() + (long)i); }
    void touch(SpillEntry& e, double wall) {  // used: the longest time starts again, also across a restart
        e.last = wall;
        const timespec t[2] = {{(time_t)wall, 0}, {(time_t)wall, 0}};
        (void)utimensat(AT_FDCWD, path(e.file).c_str(), t, AT_SYMLINK_NOFOLLOW);
    }
    bool expire(double wall, const SpillEntry* protect = nullptr) {
        bool any = false;
        for (size_t i = 0; i < list.size();)
            if (keep_s > 0 && wall - list[i]->last >= keep_s && list[i].get() != protect) { drop(i); ++n_expired; any = true; } else ++i;
        return any;
    }
    // as in host RAM: greater = worth less (hold time over, lower rank, older)
    using Worth = std::tuple<bool, int, double>;
    static Worth worth(const SpillEntry& e, double wall) { return Worth{wall - e.last >= e.hold_s, e.prio, -e.last}; }
    // make room for `need` bytes; false = only more valuable ones left, then everything stays as it is
    bool make_room(uint64_t need, const SpillEntry& mine, double wall, const SpillEntry* protect) {
        struct statvfs v {};
        uint64_t cap = quota;
        if (statvfs(dir.c_str(), &v) == 0) { const uint64_t fr = bytes + (uint64_t)v.f_bavail * v.f_frsize; cap = std::min(cap, fr > reserve ? fr - reserve : 0); }
        if (need > cap) return false;
        std::vector<std::pair<Worth, int>> c;
        for (auto& q : list) if (q.get() != protect && worth(*q, wall) > worth(mine, wall)) c.emplace_back(worth(*q, wall), q->id);
        std::sort(c.rbegin(), c.rend());
        std::vector<int> go;
        uint64_t left = bytes;
        for (auto& x : c) { if (left + need <= cap) break; for (auto& q : list) if (q->id == x.second) left -= q->disk(); go.push_back(x.second); }
        if (left + need > cap) return false;
        for (int id : go) for (size_t i = 0; i < list.size(); ++i) if (list[i]->id == id) { drop(i); ++n_evict; break; }
        return true;
    }
    // e: toks, imgs, cks, owner, prio, prompt_len, hold_s, last, data_b are set; parts cover [0, data_b) in order
    bool write(std::unique_ptr<SpillEntry> e, const std::vector<SpillPart>& parts, const Copy& copy, const Sync& sync, double wall, const SpillEntry* protect) {
        Head h{};
        std::memcpy(h.magic, "NCXSPIL1", 8);
        h.fp = fp; h.data_b = e->data_b; h.n_tok = e->toks.size(); h.n_img = e->imgs.size(); h.n_ck = e->cks.size(); h.n_sum = (h.data_b + PIECE - 1) / PIECE;
        h.prompt_len = e->prompt_len; h.prio = e->prio; h.hold_s = e->hold_s;
        std::snprintf(h.owner, sizeof h.owner, "%.120s", e->owner.c_str());
        const uint64_t body = body_b(h);
        h.head_b = e->head_b = (sizeof h + body + PAGE - 1) & ~(PAGE - 1);
        if (!make_room(e->disk(), *e, wall, protect)) return false;
        char name[40];
        static uint64_t seq = 0;
        timespec ts{};
        clock_gettime(CLOCK_REALTIME, &ts);
        std::snprintf(name, sizeof name, "%016llx.spill", (unsigned long long)((((uint64_t)ts.tv_sec << 30) | (uint64_t)ts.tv_nsec) ^ (++seq << 62)));
        e->file = name;
        const std::string tmp = path(e->file) + ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW | O_DIRECT, 0600);
        if (fd < 0) { std::fprintf(stderr, "[spill] %s: %s\n", tmp.c_str(), std::strerror(errno)); return false; }
        bool ok = true;
        std::future<bool> io;
        e->sums.clear();
        ms[0] = ms[1] = ms[2] = 0;
        size_t pi = 0;
        uint64_t pd = 0;
        for (uint64_t o = 0, k = 0; ok && o < h.data_b; o += PIECE, ++k) {
            uint8_t* b = buf[k & 1];
            const uint64_t n = std::min(PIECE, h.data_b - o);
            const double t0 = tick();
            for (uint64_t f = 0; f < n;) {
                const SpillPart& p = parts[pi];
                const uint64_t m = std::min(p.n - pd, n - f);
                if (p.host) std::memcpy(b + f, p.host + pd, m); else copy(p.dev, p.dev_off + pd, b + f, m, false);
                f += m; pd += m;
                if (pd == p.n) { ++pi; pd = 0; }
            }
            sync();
            const double t1 = tick();
            const uint64_t full = (n + PAGE - 1) & ~(PAGE - 1);
            std::memset(b + n, 0, full - n);
            e->sums.push_back(sum(b, n));
            const double t2 = tick();
            if (io.valid()) ok = io.get();
            ms[0] += t1 - t0; ms[1] += t2 - t1; ms[2] += tick() - t2;
            if (ok) io = std::async(std::launch::async, [fd, b, full, at = h.head_b + o]() { return rw(fd, b, full, at, true); });
        }
        if (io.valid()) ok = io.get() && ok;
        if (ok) {  // the header last; it can be longer than one buffer
            std::vector<uint8_t> all(h.head_b, 0);
            uint8_t* p = all.data() + sizeof h;
            auto put = [&](const auto& v) { if (!v.empty()) std::memcpy(p, v.data(), v.size() * sizeof v[0]); p += v.size() * sizeof v[0]; };
            put(e->toks); put(e->imgs); put(e->cks); put(e->sums);
            h.body_sum = sum(all.data() + sizeof h, body);
            h.head_sum = sum(&h, offsetof(Head, head_sum));
            std::memcpy(all.data(), &h, sizeof h);
            for (uint64_t o = 0; ok && o < h.head_b; o += PIECE) { const uint64_t n = std::min(PIECE, h.head_b - o); std::memcpy(buf[0], all.data() + o, n); ok = rw(fd, buf[0], n, o, true); }
        }
        const int err = errno;
        ::close(fd);
        if (ok) ok = rename(tmp.c_str(), path(e->file).c_str()) == 0;
        if (!ok) { std::fprintf(stderr, "[spill] write failed: %s\n", std::strerror(err)); unlink(tmp.c_str()); return false; }
        touch(*e, e->last);
        bytes += e->disk();
        list.push_back(std::move(e));
        ++n_write;
        return true;
    }
    // reads only the pieces that are needed and checks each one before use. false = file unusable, the target is then partly overwritten
    bool read(const SpillEntry& e, const std::vector<SpillPart>& want, const Copy& copy, const Sync& sync) {
        const int fd = ::open(path(e.file).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
        if (fd < 0) return false;
        std::vector<uint64_t> need;
        for (uint64_t k = 0; k < e.sums.size(); ++k)
            for (auto& w : want) if (w.n && w.off < (k + 1) * PIECE && w.off + w.n > k * PIECE) { need.push_back(k); break; }
        auto fetch = [&](size_t i) {
            const uint64_t o = need[i] * PIECE, n = (std::min(PIECE, e.data_b - o) + PAGE - 1) & ~(PAGE - 1);
            return std::async(std::launch::async, [fd, b = buf[i & 1], n, at = e.head_b + o]() { return rw(fd, b, n, at, false); });
        };
        bool ok = true;
        ms[0] = ms[1] = ms[2] = 0;
        std::future<bool> io;
        if (!need.empty()) io = fetch(0);
        for (size_t i = 0; ok && i < need.size(); ++i) {
            const double t0 = tick();
            ok = io.get();
            const double t1 = tick();
            const uint64_t o = need[i] * PIECE, n = std::min(PIECE, e.data_b - o);
            uint8_t* b = buf[i & 1];
            if (i + 1 < need.size()) io = fetch(i + 1);
            if (!ok || sum(b, n) != e.sums[need[i]]) { ok = false; break; }
            const double t2 = tick();
            for (auto& w : want) {
                const uint64_t a = std::max(w.off, o), z = std::min(w.off + w.n, o + n);
                if (a >= z) continue;
                if (w.host) std::memcpy(w.host + (a - w.off), b + (a - o), z - a); else copy(w.dev, w.dev_off + (a - w.off), b + (a - o), z - a, true);
            }
            sync();
            ms[2] += t1 - t0; ms[1] += t2 - t1; ms[0] += tick() - t2;
        }
        if (io.valid()) io.get();
        ::close(fd);
        return ok;
    }
};
}  // namespace ncx
