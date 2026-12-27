#include "logreg/openmp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace logreg {
namespace {

void validate_openmp_input(const Dataset& dataset,
                           const std::vector<std::size_t>& sample_indices,
                           const Model& model,
                           int num_threads) {
    if (dataset.n_samples == 0 || dataset.n_features == 0 ||
        dataset.n_samples > std::numeric_limits<std::size_t>::max() / dataset.n_features ||
        dataset.features.size() != dataset.n_samples * dataset.n_features ||
        dataset.labels.size() != dataset.n_samples) {
        throw std::invalid_argument("dataset storage does not match positive dimensions");
    }
    if (model.weights.size() != dataset.n_features) {
        throw std::invalid_argument("model weight count must match dataset feature count");
    }
    if (!std::isfinite(model.bias)) {
        throw std::invalid_argument("model bias must be finite");
    }
    for (const double weight : model.weights) {
        if (!std::isfinite(weight)) {
            throw std::invalid_argument("model weights must be finite");
        }
    }
    if (sample_indices.empty()) {
        throw std::invalid_argument("batch must contain at least one sample");
    }
    if (num_threads <= 0) {
        throw std::invalid_argument("OpenMP thread count must be positive");
    }
    if (sample_indices.size() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        throw std::length_error("batch is too large for the OpenMP loop index");
    }

    // Validate before entering the parallel region so no exception escapes an OpenMP worker.
    for (const std::size_t sample : sample_indices) {
        if (sample >= dataset.n_samples) {
            throw std::out_of_range("batch sample index is out of range");
        }
        if (dataset.labels[sample] > 1) {
            throw std::invalid_argument("dataset labels must be binary (0 or 1)");
        }
    }
}

double compute_logit(const Dataset& dataset,
                     std::size_t sample,
                     const Model& model,
                     std::uint8_t& invalid_feature) {
    double logit = model.bias;
    for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
        const double value = dataset.feature(sample, feature);
        if (!std::isfinite(value)) {
            invalid_feature = 1;
        }
        logit += model.weights[feature] * value;
    }
    return logit;
}

} // namespace

BatchGradient compute_batch_gradient_openmp(const Dataset& dataset,
                                            const std::vector<std::size_t>& sample_indices,
                                            const Model& model,
                                            int num_threads) {
    validate_openmp_input(dataset, sample_indices, model, num_threads);
    const int used_threads = sample_indices.size() < static_cast<std::size_t>(num_threads)
                                 ? static_cast<int>(sample_indices.size())
                                 : num_threads;

    std::vector<BatchGradient> partials(static_cast<std::size_t>(used_threads));
    for (auto& partial : partials) {
        partial.weight_gradient.assign(dataset.n_features, 0.0);
    }
    std::vector<std::uint8_t> invalid_feature(static_cast<std::size_t>(used_threads), 0);

#pragma omp parallel num_threads(used_threads)
    {
        const std::size_t thread_id = static_cast<std::size_t>(omp_get_thread_num());
        auto& partial = partials[thread_id];
#pragma omp for schedule(static)
        for (std::ptrdiff_t position = 0;
             position < static_cast<std::ptrdiff_t>(sample_indices.size());
             ++position) {
            const std::size_t sample = sample_indices[static_cast<std::size_t>(position)];
            const std::uint8_t label = dataset.labels[sample];
            const double logit = compute_logit(dataset, sample, model, invalid_feature[thread_id]);
            const double error = sigmoid(logit) - static_cast<double>(label);
            partial.mean_loss += binary_cross_entropy_from_logit(logit, label);
            partial.bias_gradient += error;
            for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
                partial.weight_gradient[feature] += error * dataset.feature(sample, feature);
            }
        }
    }

    for (const std::uint8_t invalid : invalid_feature) {
        if (invalid != 0) {
            throw std::invalid_argument("dataset features must be finite");
        }
    }

    BatchGradient result;
    result.weight_gradient.assign(dataset.n_features, 0.0);
    result.batch_size = sample_indices.size();
    for (const auto& partial : partials) {
        result.mean_loss += partial.mean_loss;
        result.bias_gradient += partial.bias_gradient;
        for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
            result.weight_gradient[feature] += partial.weight_gradient[feature];
        }
    }

    const double inverse_batch_size = 1.0 / static_cast<double>(result.batch_size);
    result.mean_loss *= inverse_batch_size;
    result.bias_gradient *= inverse_batch_size;
    for (double& gradient : result.weight_gradient) {
        gradient *= inverse_batch_size;
    }
    return result;
}

void train_batch_openmp(Model& model,
                        const Dataset& dataset,
                        const std::vector<std::size_t>& sample_indices,
                        double learning_rate,
                        int num_threads) {
    const BatchGradient gradient =
        compute_batch_gradient_openmp(dataset, sample_indices, model, num_threads);
    apply_sgd(model, gradient, learning_rate);
}

} // namespace logreg
