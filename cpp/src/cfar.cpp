// A two-parameter CFAR runs over a dB image and the pixels that pass are grouped into 8-connected blobs,
// which we then measure by their second moments.
#include "hormuz/core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <deque>
#include <stdexcept>

namespace hormuz {
namespace {

// Summed-area tables give the ring mean and variance in O(1) per pixel, so the 49 by 49 window is as cheap as a small one.
struct Integral {
    int rows, cols;
    std::vector<double> s1, s2, cnt;

    Integral(const float* img, const std::uint8_t* water, int r, int c)
        : rows(r), cols(c), s1((r + 1) * (c + 1), 0.0), s2((r + 1) * (c + 1), 0.0), cnt((r + 1) * (c + 1), 0.0) {
        for (int i = 0; i < r; ++i) {
            double row1 = 0, row2 = 0, rowc = 0;
            for (int j = 0; j < c; ++j) {
                const float v = img[i * c + j];
                const bool ok = water[i * c + j] != 0 && std::isfinite(v);
                row1 += ok ? v : 0.0;
                row2 += ok ? double(v) * v : 0.0;
                rowc += ok ? 1.0 : 0.0;
                const int k = (i + 1) * (c + 1) + (j + 1);
                s1[k] = s1[k - (c + 1)] + row1;
                s2[k] = s2[k - (c + 1)] + row2;
                cnt[k] = cnt[k - (c + 1)] + rowc;
            }
        }
    }

    // Sum over rows [r0, r1] and cols [c0, c1], clipped to the image.
    double box(const std::vector<double>& t, int r0, int c0, int r1, int c1) const {
        r0 = std::max(r0, 0); c0 = std::max(c0, 0);
        r1 = std::min(r1, rows - 1); c1 = std::min(c1, cols - 1);
        if (r0 > r1 || c0 > c1) return 0.0;
        const int w = cols + 1;
        return t[(r1 + 1) * w + (c1 + 1)] - t[r0 * w + (c1 + 1)] - t[(r1 + 1) * w + c0] + t[r0 * w + c0];
    }
};

Detection measure(const std::vector<int>& idx, const float* img, int cols, double pixel_m) {
    // We weight by linear power so the centroid sits on the bright hull and not on its faint sidelobes.
    double wsum = 0, mr = 0, mc = 0, peak = -std::numeric_limits<double>::infinity(), mean_db = 0;
    for (const int k : idx) {
        const double w = std::pow(10.0, img[k] / 10.0);
        wsum += w; mr += w * (k / cols); mc += w * (k % cols);
        peak = std::max(peak, double(img[k])); mean_db += img[k];
    }
    mr /= wsum; mc /= wsum;
    // I measure the shape from unweighted pixel moments about their own mean. Around the power weighted centre a bright bridge at one end of the hull
    // would add to the spread and make the ship look longer.
    const double n = static_cast<double>(idx.size());
    double ur = 0, uc = 0;
    for (const int k : idx) { ur += k / cols; uc += k % cols; }
    ur /= n; uc /= n;
    double crr = 0, ccc = 0, crc = 0;
    for (const int k : idx) {
        const double dr = k / cols - ur, dc = k % cols - uc;
        crr += dr * dr; ccc += dc * dc; crc += dr * dc;
    }
    crr /= n; ccc /= n; crc /= n;
    const double tr = crr + ccc, disc = std::sqrt(std::max(0.0, (crr - ccc) * (crr - ccc) / 4 + crc * crc));
    const double l1 = tr / 2 + disc, l2 = std::max(0.0, tr / 2 - disc);
    Detection d;
    d.row = mr; d.col = mc; d.pixels = static_cast<int>(idx.size());
    // L pixels in a row have variance (L^2 - 1) / 12 along the row, so L = sqrt(12 var + 1).
    d.length_m = std::sqrt(12.0 * l1 + 1.0) * pixel_m;
    d.width_m = std::sqrt(12.0 * l2 + 1.0) * pixel_m;
    d.orientation_rad = 0.5 * std::atan2(2 * crc, ccc - crr);
    d.peak = peak; d.mean = mean_db / n;
    return d;
}

}  // namespace

std::vector<Detection> cfar_detect(const float* img, const std::uint8_t* water, int rows, int cols, const CfarParams& p) {
    if (p.guard_radius >= p.background_radius) throw std::invalid_argument("guard_radius must be below background_radius");
    const Integral I(img, water, rows, cols);
    const int G = p.guard_radius, B = p.background_radius;
    const double full_ring = double((2 * B + 1) * (2 * B + 1) - (2 * G + 1) * (2 * G + 1));
    std::vector<std::uint8_t> hit(static_cast<std::size_t>(rows) * cols, 0);

#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const int k = i * cols + j;
            if (!water[k] || !std::isfinite(img[k])) continue;
            const double n = I.box(I.cnt, i - B, j - B, i + B, j + B) - I.box(I.cnt, i - G, j - G, i + G, j + G);
            if (n < p.min_background_share * full_ring) continue;
            const double s1 = I.box(I.s1, i - B, j - B, i + B, j + B) - I.box(I.s1, i - G, j - G, i + G, j + G);
            const double s2 = I.box(I.s2, i - B, j - B, i + B, j + B) - I.box(I.s2, i - G, j - G, i + G, j + G);
            const double mu = s1 / n, var = std::max(s2 / n - mu * mu, 1e-12);
            hit[k] = img[k] > mu + p.k_sigma * std::sqrt(var);
        }
    }

    std::vector<Detection> out;
    std::vector<int> blob;
    std::deque<int> queue;
    for (int start = 0; start < rows * cols; ++start) {
        if (hit[start] != 1) continue;
        blob.clear(); queue.assign(1, start); hit[start] = 2;
        while (!queue.empty()) {
            const int k = queue.front(); queue.pop_front();
            blob.push_back(k);
            const int r = k / cols, c = k % cols;
            for (int dr = -1; dr <= 1; ++dr)
                for (int dc = -1; dc <= 1; ++dc) {
                    const int rr = r + dr, cc = c + dc;
                    if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue;
                    const int kk = rr * cols + cc;
                    if (hit[kk] == 1) { hit[kk] = 2; queue.push_back(kk); }
                }
        }
        if (static_cast<int>(blob.size()) >= p.min_pixels) out.push_back(measure(blob, img, cols, p.pixel_m));
    }
    return out;
}

}  // namespace hormuz
