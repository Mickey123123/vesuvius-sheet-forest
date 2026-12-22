// Sheet Forest. C++17 core, CPU only. See docs/ALGORITHM.md.
// The input is a dense binary mask in [row, column, depth] order.
// Spatial positions refer to voxel centers. Twice the midpoint is an exact integer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {
struct Mark {
    int lo, hi;
    int mid() const { return lo + hi; }
    int width() const { return hi - lo + 1; }
};
inline Mark run(const uint8_t *a, int d, int j) {
    int i = j;
    while (i && a[i - 1])
        --i;
    while (j + 1 < d && a[j + 1])
        ++j;
    return {i, j};
}
inline int match(const uint8_t *a, const uint8_t *b, int d, Mark p, int dy, Mark &q, int &overlap) {
    // dy = target origin minus source origin.
    int start = p.lo - dy, stop = p.hi - dy;
    if (start < 1 || stop >= d - 1)
        return 1;
    int i = start;
    while (i <= stop && !b[i])
        ++i;
    if (i > stop)
        return 2;
    q = run(b, d, i);
    if (q.lo == 0 || q.hi >= d - 1 || q.width() > 10)
        return 3;
    int left = q.lo + dy, right = q.hi + dy;
    if (left < 1 || right >= d - 1)
        return 1;
    for (int t = q.hi + 1; t <= stop; t++)
        if (b[t])
            return 4;
    for (int t = left; t < p.lo; t++)
        if (a[t])
            return 5;
    for (int t = p.hi + 1; t <= right; t++)
        if (a[t])
            return 5;
    if (std::abs(q.mid() + 2 * dy - p.mid()) > 6)
        return 6;
    overlap = std::min(p.hi, right) - std::max(p.lo, left) + 1;
    return 0;
}
} // namespace
namespace {
struct State {
    int u;
    uint16_t a, b;
    int link[4] = {-1, -1, -1, -1}; // +X,+Z,-X,-Z
    int16_t penalty[2] = {0, 0};
    uint16_t radius = 0;
    int ctr() const { return a + b; }
};
// The data layout is shared with the NumPy dtype in sheets/core.py.
struct Record {
    int32_t column, group, component;
    uint16_t midpoint;
    uint8_t radius, width, eligible, internal, exceptional, pad;
};
static_assert(sizeof(Record) == 20);
static_assert(offsetof(Record, midpoint) == 12);
struct Connectivity {
    std::vector<int> parent;
    explicit Connectivity(size_t n) : parent(n, -1) {}
    int root(int v) {
        int p = v;
        while (parent[p] >= 0)
            p = parent[p];
        while (v != p) {
            int t = parent[v];
            parent[v] = p;
            v = t;
        }
        return p;
    }
    void add(int v, int w) {
        v = root(v);
        w = root(w);
        if (v == w)
            return;
        if (parent[v] > parent[w])
            std::swap(v, w);
        parent[v] += parent[w];
        parent[w] = v;
    }
};
struct Groups {
    using Set = std::unordered_set<int>;
    static constexpr int limit = 192;
    std::vector<int> parent, next, seen;
    std::vector<std::unique_ptr<Set>> big;
    const std::vector<State> &nodes;
    int step = 0;
    explicit Groups(const std::vector<State> &a, int cells)
        : parent(a.size(), -1), next(a.size()), seen(cells, 0), big(a.size()), nodes(a) {
        for (int i = 0; i < int(a.size()); i++)
            next[i] = i;
    }

    int root(int i) {
        int r = i;
        while (parent[r] >= 0)
            r = parent[r];
        while (r != i) {
            int j = parent[i];
            parent[i] = r;
            i = j;
        }
        return r;
    }
    template <class F> void visit(int p, const F &f) {
        int i = p;
        do {
            f(nodes[i].u);
            i = next[i];
        } while (i != p);
    }
    int join(int i, int j) {
        int a = root(i), b = root(j);
        if (a == b)
            return 0;
        if (parent[a] > parent[b])
            std::swap(a, b);
        bool conflict = false;
        if (big[a]) {
            if (int(big[a]->size()) != -parent[a])
                throw std::logic_error("inconsistent component");
            int t = b;
            do {
                if (big[a]->count(nodes[t].u)) {
                    conflict = true;
                    break;
                }
                t = next[t];
            } while (t != b);
        } else {
            ++step;
            visit(a, [&](int u) { seen[u] = step; });
            visit(b, [&](int u) { conflict |= (seen[u] == step); });
        }
        if (conflict)
            return 2;
        if (big[a] == nullptr && -(parent[a] + parent[b]) >= limit) {
            big[a] = std::make_unique<Set>();
            visit(a, [&](int u) { big[a]->insert(u); });
        }
        if (big[a])
            visit(b, [&](int u) { big[a]->insert(u); });
        big[b].reset();
        std::swap(next[a], next[b]);
        parent[a] += parent[b];
        parent[b] = a;
        return 1;
    }
};
} // namespace

// Assign a stable integer to each valid run on the sampled grid. A second
// pass writes the exact number of records into the caller's output buffer.
extern "C" int sf_trace(const uint8_t *src, const int32_t *guide, int h, int w, int d, int rz,
                        int rx, int mode, int raster, int stride, Record **output,
                        uint64_t *stats) {
    if (!src || !guide || !output || !stats || h < 1 || w < 1 || d < 3 || d > 32767 || rz < 0 ||
        rx < 0 || rz >= h || rx >= w || stride < 1 || stride > 16 || rz >= stride || rx >= stride ||
        mode < 0 || mode > 1 || raster < 0 || raster > 1)
        return -1;
    *output = nullptr;
    std::fill(stats, stats + 8, 0);
    if (static_cast<int64_t>(w) * h > 1000000000 || static_cast<int64_t>(w) * h * d > 50000000000LL)
        return -2;
    for (int x = 0; x < w; ++x)
        if (guide[x] < -100000000 || guide[x] > 100000000)
            return -2;
    try {
        int H = (h - 1 - rz) / stride + 1, W = (w - 1 - rx) / stride + 1, L = W * H;
        std::vector<int> ptr(L + 1);
        std::vector<State> nodes;
        nodes.reserve(std::min(size_t(L) * 12, size_t(24000000)));
        auto raw = [&](int x, int z) { return src + (ptrdiff_t(z) * w + x) * d; };
        for (int u = 0; u < L; u++) {
            ptr[u] = int(nodes.size());
            int z = u / W * stride + rz, x = u % W * stride + rx;
            auto a = raw(x, z);
            for (int i = 0; i < d; i++)
                if (a[i]) {
                    int k = i;
                    while (i + 1 < d && a[i + 1])
                        ++i;
                    if (k > 0 && i < d - 1 && i - k < 10) {
                        if (nodes.size() >= 100000000)
                            return -3;
                        nodes.push_back(State{u, uint16_t(k), uint16_t(i)});
                    }
                }
        }
        const int N = ptr[L] = int(nodes.size());
        stats[0] = N;
        // Each proposed coarse edge is traced in the real volume, one unit at a time.
        for (int u = 0; u < L; u++) {
            int z = u / W * stride + rz, x = u % W * stride + rx;
            for (int dir = 0; dir < 2; dir++) {
                const int dx = dir == 0, dz = 1 - dx;
                if (z + stride * dz >= h || x + stride * dx >= w)
                    continue;
                int dest = u + dx + dz * W, pos = ptr[dest];
                for (int i = ptr[u]; i < ptr[u + 1]; i++) {
                    State &v = nodes[i];
                    Mark p = {v.a, v.b}, q, b;
                    int overlap, back;
                    bool paired = true;
                    int rough = 0, previous = 0, worst = 12;
                    for (int s = 0; s < stride; s++) {
                        auto a = raw(x + s * dx, z + s * dz),
                             t = raw(x + (s + 1) * dx, z + (s + 1) * dz);
                        int off = guide[x + (s + 1) * dx] - guide[x + s * dx];
                        if (match(a, t, d, p, off, q, overlap) != 0) {
                            paired = false;
                            break;
                        }
                        if (match(t, a, d, q, -off, b, back) != 0 || b.lo != p.lo || b.hi != p.hi ||
                            back != overlap)
                            return -10;
                        int move = q.mid() + 2 * off - p.mid();
                        rough +=
                            std::abs(q.width() - p.width()) + (s ? std::abs(previous - move) : 0);
                        previous = move;
                        worst = std::min(worst, overlap);
                        p = q;
                    }
                    if (!paired)
                        continue;
                    while (pos < ptr[dest + 1] && nodes[pos].ctr() < p.mid())
                        ++pos;
                    if (pos >= ptr[dest + 1] || int(nodes[pos].a) != p.lo ||
                        int(nodes[pos].b) != p.hi)
                        return -11;
                    if (nodes[pos].link[dir + 2] != -1)
                        return -12;
                    int distance =
                        std::abs(p.mid() + 2 * (guide[x + stride * dx] - guide[x]) - v.ctr());
                    if (distance > 5 * stride)
                        continue;
                    v.link[dir] = pos;
                    nodes[pos].link[dir + 2] = i;
                    v.penalty[dir] = std::min(
                        120, mode == 0 ? rough * 2 + distance + std::max(0, 4 - worst) * 4
                                       : rough + distance * 3 + std::max(0, 5 - worst) * 6);
                    stats[1 + dir]++;
                }
            }
        }
        std::vector<int> frontier;
        frontier.reserve(N);
        for (int i = 0; i < N; i++) {
            auto &a = nodes[i];
            bool ok = true;
            for (int k = 0; k < 4; k++) {
                int t = (k + 1) % 4, v = a.link[k], w0 = a.link[t];
                if (v < 0 || w0 < 0 || nodes[v].link[t] < 0 ||
                    nodes[v].link[t] != nodes[w0].link[k]) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                frontier.push_back(i);
            else
                a.radius = 255;
        }
        stats[3] = frontier.size();
        for (size_t p = 0; p < frontier.size(); p++) {
            int i = frontier[p];
            for (int v : nodes[i].link)
                if (v >= 0 && nodes[v].radius == 255 && nodes[i].radius < 254) {
                    nodes[v].radius = nodes[i].radius + 1;
                    frontier.push_back(v);
                }
        }
        std::vector<int>().swap(frontier);
        // Retain unconstrained connectivity for a matched baseline. It never
        // influences the ranked edges or the single-depth acceptance test.
        Connectivity raw_groups(nodes.size());
        Groups g(nodes, L);
        // Bucket-order by the weaker of the two neighborhood radii, then local bends,
        // support at the weakest step, and distance moved in scanner coordinates.
        std::vector<std::vector<int>> buckets(256 * 128);
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 2; k++) {
                auto &s = nodes[i];
                int v = s.link[k];
                if (v < 0)
                    continue;
                int score =
                    raster ? 0 : std::min(s.radius, nodes[v].radius) * 128 + 127 - s.penalty[k];
                raw_groups.add(i, v);
                buckets[score].push_back(i * 2 + k);
            }
        for (int h0 = int(buckets.size()) - 1; h0 >= 0; h0--) {
            auto &edges = buckets[h0];
            if (mode && !raster)
                std::reverse(edges.begin(), edges.end());
            for (int e : edges) {
                int i = e / 2;
                int kind = g.join(i, nodes[i].link[e % 2]);
                stats[4 + kind]++;
            }
        }
        if (stats[1] + stats[2] != stats[4] + stats[5] + stats[6])
            return -13;
        std::unique_ptr<Record[]> saved(new Record[N]);
        for (int i = 0; i < N; i++) {
            auto &s = nodes[i];
            const int group = g.root(i), component = raw_groups.root(i);
            uint8_t edges = 0, valid = 0, conflict = 0;
            for (int k = 0; k < 4; k++) {
                if (s.link[k] < 0)
                    continue;
                edges |= 1 << k;
                if (g.root(s.link[k]) == group)
                    valid |= 1 << k;
                else
                    conflict |= 1 << k;
            }
            if (group == i)
                stats[7]++;
            saved[i] = {s.u,
                        group,
                        component,
                        uint16_t(s.ctr()),
                        uint8_t(s.radius),
                        uint8_t(s.b - s.a + 1),
                        edges,
                        valid,
                        conflict,
                        0};
        }
        *output = saved.release();
        return 0;
    } catch (const std::bad_alloc &) {
        return -20;
    } catch (...) {
        return -99;
    }
}
extern "C" void sf_free(Record *output) {
    delete[] output;
}

// Inverse of a piecewise affine chart on a regular sheet.
// Barycentric evaluation admits both triangles sharing an edge but excludes
// overlapping parts of a non-injective positive-orientation map.
extern "C" int sf_inverse(int h, int w, const double *uv, const uint8_t *complete, int H, int W,
                          double *x, double *y, unsigned char *state) {
    int reject = 0;
    for (int i = 0; i < h - 1; i++)
        for (int j = 0; j < w - 1; j++) {
            const int p = i * w + j;
            if (!complete[i * (w - 1) + j])
                continue;
            const int tri[6] = {p, p + 1, p + w, p + w + 1, p + w, p + 1};
            for (int a = 0; a < 6; a += 3) {
                const int a0 = tri[a], a1 = tri[a + 1], a2 = tri[a + 2];
                const double *u = &uv[2 * a0], *v = &uv[2 * a1], *r = &uv[2 * a2];
                double vx = v[0] - u[0], vy = v[1] - u[1], rx = r[0] - u[0], ry = r[1] - u[1];
                double det = vx * ry - vy * rx;
                if (det <= .12f) {
                    reject++;
                    continue;
                }
                int i0 = std::max(0, int(std::floor(std::min(u[1], std::min(v[1], r[1])))));
                int i1 = std::min(H - 1, int(std::ceil(std::max(u[1], std::max(v[1], r[1])))));
                int j0 = std::max(0, int(std::floor(std::min(u[0], std::min(v[0], r[0])))));
                int j1 = std::min(W - 1, int(std::ceil(std::max(u[0], std::max(v[0], r[0])))));
                for (int row = i0; row <= i1; row++)
                    for (int col = j0; col <= j1; col++) {
                        double dx = col - u[0], dy = row - u[1];
                        double wt1 = (dx * ry - dy * rx) / det, wt2 = (dy * vx - dx * vy) / det;
                        if (wt1 < -1.e-9 || wt2 < -1.e-9 || wt1 + wt2 > 1. + 1.e-9)
                            continue;
                        int dest = row * W + col;
                        double px = a == 0 ? j + wt1 : j + 1 - wt1;
                        double py = a == 0 ? i + wt2 : i + 1 - wt2;
                        if (state[dest] &&
                            (std::abs(px - x[dest]) > 1e-6 || std::abs(py - y[dest]) > 1e-6)) {
                            state[dest] = 2;
                            continue;
                        }
                        x[dest] = px;
                        y[dest] = py;
                        if (state[dest] == 0)
                            state[dest] = 1;
                    }
            }
        }
    return reject;
}
