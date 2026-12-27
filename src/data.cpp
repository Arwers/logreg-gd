#include "logreg/data.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace logreg {
namespace {

std::uint64_t mix_seed(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

double sigmoid(double value) {
    if (value >= 0.0) {
        return 1.0 / (1.0 + std::exp(-value));
    }
    const double exp_value = std::exp(value);
    return exp_value / (1.0 + exp_value);
}

void validate_dataset(const Dataset& dataset) {
    if (dataset.n_samples == 0 || dataset.n_features == 0) {
        throw std::invalid_argument("dataset dimensions must be positive");
    }
    if (dataset.n_samples > std::numeric_limits<std::size_t>::max() / dataset.n_features) {
        throw std::length_error("dataset dimensions overflow feature storage size");
    }
    if (dataset.features.size() != dataset.n_samples * dataset.n_features ||
        dataset.labels.size() != dataset.n_samples) {
        throw std::invalid_argument("dataset storage does not match its dimensions");
    }
    for (const double value : dataset.features) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("dataset features must be finite");
        }
    }
    for (const std::uint8_t label : dataset.labels) {
        if (label > 1) {
            throw std::invalid_argument("dataset labels must be binary (0 or 1)");
        }
    }
}

std::array<std::size_t, 3> stratified_counts(std::size_t count) {
    constexpr std::array<double, 3> proportions{0.70, 0.15, 0.15};
    std::array<std::size_t, 3> result{};
    std::array<double, 3> fractional{};
    std::size_t assigned = 0;
    for (std::size_t split = 0; split < proportions.size(); ++split) {
        const double exact = static_cast<double>(count) * proportions[split];
        result[split] = static_cast<std::size_t>(std::floor(exact));
        fractional[split] = exact - static_cast<double>(result[split]);
        assigned += result[split];
    }

    std::array<std::size_t, 3> order{0, 1, 2};
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        return fractional[left] > fractional[right];
    });
    for (std::size_t remaining = count - assigned, i = 0; remaining > 0; --remaining, ++i) {
        ++result[order[i]];
    }

    // Keep both classes represented in each split whenever a class has >= 3 rows.
    for (std::size_t recipient = 0; recipient < result.size(); ++recipient) {
        if (result[recipient] != 0) {
            continue;
        }
        std::size_t donor = result.size();
        for (std::size_t candidate = 0; candidate < result.size(); ++candidate) {
            if (result[candidate] > 1 &&
                (donor == result.size() || result[candidate] > result[donor])) {
                donor = candidate;
            }
        }
        if (donor == result.size()) {
            throw std::logic_error("cannot allocate class across all data splits");
        }
        --result[donor];
        ++result[recipient];
    }
    return result;
}

Dataset select_rows(const Dataset& source, const std::vector<std::size_t>& indices) {
    Dataset selected;
    selected.n_samples = indices.size();
    selected.n_features = source.n_features;
    selected.features.reserve(selected.n_samples * selected.n_features);
    selected.labels.reserve(selected.n_samples);
    for (const std::size_t index : indices) {
        const std::size_t offset = index * source.n_features;
        selected.features.insert(selected.features.end(),
                                 source.features.begin() + static_cast<std::ptrdiff_t>(offset),
                                 source.features.begin() +
                                     static_cast<std::ptrdiff_t>(offset + source.n_features));
        selected.labels.push_back(source.labels[index]);
    }
    return selected;
}

Standardizer fit_standardizer(const Dataset& train) {
    Standardizer standardizer;
    standardizer.mean.resize(train.n_features);
    standardizer.scale.resize(train.n_features);
    for (std::size_t column = 0; column < train.n_features; ++column) {
        long double sum = 0.0L;
        for (std::size_t sample = 0; sample < train.n_samples; ++sample) {
            sum += static_cast<long double>(train.feature(sample, column));
        }
        const long double mean = sum / static_cast<long double>(train.n_samples);

        long double squared_deviation = 0.0L;
        for (std::size_t sample = 0; sample < train.n_samples; ++sample) {
            const long double delta = static_cast<long double>(train.feature(sample, column)) - mean;
            squared_deviation += delta * delta;
        }
        const long double variance = squared_deviation / static_cast<long double>(train.n_samples);
        const double mean_as_double = static_cast<double>(mean);
        const double scale = variance == 0.0L ? 1.0 : static_cast<double>(std::sqrt(variance));
        if (!std::isfinite(mean_as_double) || !std::isfinite(scale) || scale <= 0.0) {
            throw std::overflow_error("feature statistics are outside the double range");
        }
        standardizer.mean[column] = mean_as_double;
        standardizer.scale[column] = scale;
    }
    return standardizer;
}

void apply_standardizer(Dataset& dataset, const Standardizer& standardizer) {
    for (std::size_t sample = 0; sample < dataset.n_samples; ++sample) {
        const std::size_t offset = sample * dataset.n_features;
        for (std::size_t column = 0; column < dataset.n_features; ++column) {
            dataset.features[offset + column] =
                (dataset.features[offset + column] - standardizer.mean[column]) /
                standardizer.scale[column];
        }
    }
}

} // namespace

double Dataset::feature(std::size_t sample, std::size_t column) const {
    if (sample >= n_samples || column >= n_features) {
        throw std::out_of_range("dataset feature index is out of range");
    }
    return features[sample * n_features + column];
}

Dataset generate_dataset(std::size_t n_samples,
                         std::size_t n_features,
                         std::uint64_t seed) {
    if (n_samples == 0 || n_features == 0) {
        throw std::invalid_argument("n_samples and n_features must be positive");
    }
    if (n_samples > std::numeric_limits<std::size_t>::max() / n_features) {
        throw std::length_error("requested feature matrix is too large");
    }

    Dataset dataset;
    dataset.n_samples = n_samples;
    dataset.n_features = n_features;
    dataset.features.resize(n_samples * n_features);
    dataset.labels.resize(n_samples);

    // Independent engines keep feature, truth-weight, and label streams apart.
    std::mt19937_64 feature_engine(mix_seed(seed ^ 0x243f6a8885a308d3ULL));
    std::mt19937_64 weight_engine(mix_seed(seed ^ 0x13198a2e03707344ULL));
    std::mt19937_64 label_engine(mix_seed(seed ^ 0xa4093822299f31d0ULL));
    std::normal_distribution<double> standard_normal(0.0, 1.0);
    std::vector<double> true_weights(n_features);

    for (double& weight : true_weights) {
        weight = standard_normal(weight_engine);
    }
    for (double& feature_value : dataset.features) {
        feature_value = standard_normal(feature_engine);
    }
    for (std::size_t sample = 0; sample < n_samples; ++sample) {
        double logit = 0.0;
        const std::size_t offset = sample * n_features;
        for (std::size_t column = 0; column < n_features; ++column) {
            logit += dataset.features[offset + column] * true_weights[column];
        }
        std::bernoulli_distribution draw_label(sigmoid(logit));
        dataset.labels[sample] = static_cast<std::uint8_t>(draw_label(label_engine));
    }
    return dataset;
}

PreparedSplits prepare_splits(const Dataset& dataset, std::uint64_t seed) {
    validate_dataset(dataset);

    std::array<std::vector<std::size_t>, 2> class_indices;
    for (std::size_t sample = 0; sample < dataset.n_samples; ++sample) {
        class_indices[dataset.labels[sample]].push_back(sample);
    }
    for (const auto& indices : class_indices) {
        if (indices.size() < 3) {
            throw std::invalid_argument(
                "stratified 70/15/15 split needs at least 3 examples in each class");
        }
    }

    std::array<std::vector<std::size_t>, 3> split_indices;
    for (std::size_t label = 0; label < class_indices.size(); ++label) {
        std::mt19937_64 class_engine(mix_seed(seed ^ (0x082efa98ec4e6c89ULL + label)));
        auto& indices = class_indices[label];
        std::shuffle(indices.begin(), indices.end(), class_engine);
        const auto counts = stratified_counts(indices.size());
        std::size_t offset = 0;
        for (std::size_t split = 0; split < split_indices.size(); ++split) {
            split_indices[split].insert(split_indices[split].end(),
                                        indices.begin() + static_cast<std::ptrdiff_t>(offset),
                                        indices.begin() + static_cast<std::ptrdiff_t>(offset + counts[split]));
            offset += counts[split];
        }
    }

    for (std::size_t split = 0; split < split_indices.size(); ++split) {
        std::mt19937_64 split_engine(mix_seed(seed ^ (0x452821e638d01377ULL + split)));
        std::shuffle(split_indices[split].begin(), split_indices[split].end(), split_engine);
    }

    PreparedSplits prepared;
    prepared.train = select_rows(dataset, split_indices[0]);
    prepared.validation = select_rows(dataset, split_indices[1]);
    prepared.test = select_rows(dataset, split_indices[2]);
    prepared.standardizer = fit_standardizer(prepared.train);
    apply_standardizer(prepared.train, prepared.standardizer);
    apply_standardizer(prepared.validation, prepared.standardizer);
    apply_standardizer(prepared.test, prepared.standardizer);
    return prepared;
}

} // namespace logreg
