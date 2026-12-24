/*
MIT License

Copyright (c) 2026 Hao Xiong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Adapted from ShawXh/qip_cvpr24, revision 6cddc89.
*/

// Optional scalar QIP readout for precomputed normalized inner products.
// Calls share a single random stream and execute under the Python GIL.
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
std::mt19937 rng(0);
std::uniform_real_distribution<double> uniform(0., 1.);

double probability(int index, int states, double phase) {
    // Squared modulus of the normalized geometric sum. Reducing the sine
    // arguments modulo pi preserves this ratio after squaring.
    double delta = phase - static_cast<double>(index) / states;
    delta -= std::nearbyint(delta);
    if (delta == 0.) return 1.;
    double scaled = states * delta;
    scaled -= std::nearbyint(scaled);
    const double ratio = std::sin(pi * scaled) / (states * std::sin(pi * delta));
    return std::min(1., ratio * ratio);
}

int draw(double phase, int states, std::vector<double>* cache) {
    double remaining = uniform(rng);
    const int right = static_cast<int>(std::ceil(states * phase));
    const int left = static_cast<int>(std::floor(states * phase));
    // Visit bins from the two nearest grid points outwards. Each subsequent
    // shot for this input can reuse exactly the same prefix of probabilities.
    for (int i = 0; i < states; ++i) {
        const int idx = (i % 2 == 0) ? (right + i / 2) % states
                                     : (left - i / 2 + states) % states;
        if (cache && static_cast<std::size_t>(i) < cache->size()) {
            remaining -= (*cache)[i];
        } else {
            const double p = probability(idx, states, phase);
            if (cache) cache->push_back(p);
            remaining -= p;
        }
        if (remaining < 0.) return idx;
    }
    // Only reachable if the cumulative probability rounds below the draw.
    return (left + states / 2 + 1) % states;
}

double readout(double score, int states, int shots, bool average) {
    if (score > 1.) return 1.;
    if (score < -1.) return -1.;
    const double phase = .5 * std::acos(-score) / pi;
    const auto decode = [states](int idx) { return -std::cos(2 * pi * idx / states); };
    if (shots == 1) return decode(draw(phase, states, nullptr));

    std::vector<double> cache;
    std::unordered_map<int, int> counts;
    counts.reserve(shots * 10);
    for (int i = 0; i < shots; ++i) ++counts[draw(phase, states, &cache)];

    // Keep the upstream iteration order for tied modes and rounded averages.
    int winner = 0, peak = 0;
    double sum = 0.;
    for (const auto& entry : counts) {
        if (average) {
            sum += decode(entry.first) * entry.second;
        } else if (entry.second > peak) {
            peak = entry.second;
            winner = entry.first;
        }
    }
    return average ? sum / shots : decode(winner);
}

torch::Tensor qip(torch::Tensor x, int bits, int sample_times, const std::string& mode) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat32 &&
                x.layout() == torch::kStrided && x.is_contiguous() && !x.is_neg(),
                "Expected a contiguous CPU float32 tensor without a negative bit");
    TORCH_CHECK(!x.requires_grad(), "Detach inputs before in-place QIP readout");
    TORCH_CHECK(bits >= 1 && bits <= 30, "Expected 1 through 30 phase bits");
    TORCH_CHECK(sample_times >= 0 && sample_times <= (INT_MAX / 10 - 1) / 2,
                "Invalid sample_times");
    TORCH_CHECK(mode == "mode" || mode == "avg", "Expected mode or avg");
    auto* data = x.data_ptr<float>();
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) {
        TORCH_CHECK(std::isfinite(data[i]), "Expected finite inner products");
    }
    x.unsafeGetTensorImpl()->bump_version();
    for (int64_t i = 0; i < n; ++i) {
        data[i] = readout(data[i], 1 << bits, 2 * sample_times + 1, mode == "avg");
    }
    return x;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("set_seed", [](int seed) { rng.seed(static_cast<unsigned>(seed)); });
    module.def("myrand", [] { return uniform(rng); });
    module.def("qip", &qip, "Replace each input in place using 2 * sample_times + 1 shots.",
               pybind11::arg("tensor"), pybind11::arg("bits"),
               pybind11::arg("sample_times"), pybind11::arg("mode"));
}
