// clap_perf_test.cpp
//
// Minimal, deterministic benchmark harness for verifying the
// "Optimize KD-tree split: avoid initializer_list std::min/max in
// middleSplit_" commit in include/nanoflann.hpp.
//
// This harness builds a KDTreeSingleIndexAdaptor over a fixed, seeded
// 3D point cloud and times only the tree construction (buildIndex ->
// divideTree -> middleSplit_), which is the code path affected by the
// change. It prints exactly one machine-parseable line:
//   PERF_TIME_SEC=<seconds>
//
// This file is intentionally identical across the "before" and "after"
// trees so that only include/nanoflann.hpp differs between runs.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <nanoflann.hpp>
#include <vector>

namespace
{
// Simple 3D point cloud with a fixed, deterministic pseudo-random
// generator (no wall-clock seeding) so results are reproducible.
template <typename T>
struct PointCloud
{
    struct Point
    {
        T x, y, z;
    };
    std::vector<Point> pts;

    inline size_t kdtree_get_point_count() const { return pts.size(); }

    inline T kdtree_get_pt(const size_t idx, const size_t dim) const
    {
        if (dim == 0) return pts[idx].x;
        if (dim == 1) return pts[idx].y;
        return pts[idx].z;
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const
    {
        return false;
    }
};

template <typename T>
void generateFixedPointCloud(PointCloud<T>& cloud, const size_t N)
{
    cloud.pts.resize(N);
    // Fixed seed: deterministic across runs and across before/after trees.
    unsigned int seed = 20260724u;
    auto         next = [&seed]() -> T {
        // Simple xorshift-style LCG, deterministic and fast.
        seed = seed * 1664525u + 1013904223u;
        return static_cast<T>(seed) / static_cast<T>(4294967295ULL);
    };
    for (size_t i = 0; i < N; i++)
    {
        cloud.pts[i].x = next() * static_cast<T>(100.0);
        cloud.pts[i].y = next() * static_cast<T>(100.0);
        cloud.pts[i].z = next() * static_cast<T>(100.0);
    }
}
}  // namespace

int main()
{
    using num_t = double;
    const size_t N = 3000000;  // 3M points, matching the commit's evidence.

    PointCloud<num_t> cloud;
    generateFixedPointCloud(cloud, N);

    using my_kd_tree_t = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<num_t, PointCloud<num_t>>, PointCloud<num_t>, 3 /* dim */
        >;

    const auto t0 = std::chrono::steady_clock::now();
    my_kd_tree_t index(3 /*dim*/, cloud, {10 /* max leaf */});
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    // Touch the index so the build cannot be optimized away, without
    // affecting the timed region above.
    num_t        query_pt[3] = {50.0, 50.0, 50.0};
    size_t       ret_index   = 0;
    num_t        out_dist_sqr = 0;
    nanoflann::KNNResultSet<num_t> resultSet(1);
    resultSet.init(&ret_index, &out_dist_sqr);
    index.findNeighbors(resultSet, &query_pt[0]);

    std::fprintf(stderr, "ret_index=%zu out_dist_sqr=%f\n", ret_index, out_dist_sqr);
    std::printf("PERF_TIME_SEC=%.6f\n", elapsed);
    return 0;
}
