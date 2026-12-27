#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace logreg {

// Owned, row-major feature storage: features[sample * n_features + feature].
// Labels are binary and stored separately; model bias is not part of this matrix.
struct Dataset {
    std::size_t n_samples = 0;
    std::size_t n_features = 0;
    std::vector<double> features;
    std::vector<std::uint8_t> labels;

    double feature(std::size_t sample, std::size_t column) const;
};

struct Standardizer {
    std::vector<double> mean;
    std::vector<double> scale;
};

struct PreparedSplits {
    Dataset train;
    Dataset validation;
    Dataset test;
    Standardizer standardizer; // Fitted from train only.
};

// Generates N(0, 1) features and labels from Bernoulli(sigmoid(X * w_true)).
Dataset generate_dataset(std::size_t n_samples,
                         std::size_t n_features,
                         std::uint64_t seed);

// Makes deterministic, stratified 70/15/15 splits, then fits z-score on train
// and applies that transform to all splits. Each class must have >= 3 samples.
PreparedSplits prepare_splits(const Dataset& dataset, std::uint64_t seed);

} // namespace logreg
