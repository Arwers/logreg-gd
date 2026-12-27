#include "logreg/model.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace logreg {
namespace {

void validate_model(const Model& model, std::size_t n_features) {
    if (model.weights.size() != n_features) {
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
}

void validate_dataset_shape(const Dataset& dataset) {
    if (dataset.n_samples == 0 || dataset.n_features == 0 ||
        dataset.n_samples > std::numeric_limits<std::size_t>::max() / dataset.n_features ||
        dataset.features.size() != dataset.n_samples * dataset.n_features ||
        dataset.labels.size() != dataset.n_samples) {
        throw std::invalid_argument("dataset storage does not match positive dimensions");
    }
}

double compute_logit(const Dataset& dataset, std::size_t sample_index, const Model& model) {
    double logit = model.bias;
    for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
        const double value = dataset.feature(sample_index, feature);
        if (!std::isfinite(value)) {
            throw std::invalid_argument("dataset features must be finite");
        }
        logit += model.weights[feature] * value;
    }
    return logit;
}

double softplus(double value) {
    if (value > 0.0) {
        return value + std::log1p(std::exp(-value));
    }
    return std::log1p(std::exp(value));
}

} // namespace

double sigmoid(double logit) {
    if (logit >= 0.0) {
        return 1.0 / (1.0 + std::exp(-logit));
    }
    const double exp_logit = std::exp(logit);
    return exp_logit / (1.0 + exp_logit);
}

double binary_cross_entropy_from_logit(double logit, std::uint8_t label) {
    if (label > 1) {
        throw std::invalid_argument("binary cross-entropy label must be 0 or 1");
    }
    return label == 1 ? softplus(-logit) : softplus(logit);
}

BatchGradient compute_batch_gradient(const Dataset& dataset,
                                     const std::vector<std::size_t>& sample_indices,
                                     const Model& model) {
    validate_dataset_shape(dataset);
    validate_model(model, dataset.n_features);
    if (sample_indices.empty()) {
        throw std::invalid_argument("batch must contain at least one sample");
    }

    BatchGradient result;
    result.weight_gradient.assign(dataset.n_features, 0.0);
    result.batch_size = sample_indices.size();
    for (const std::size_t sample : sample_indices) {
        if (sample >= dataset.n_samples) {
            throw std::out_of_range("batch sample index is out of range");
        }
        const std::uint8_t label = dataset.labels[sample];
        if (label > 1) {
            throw std::invalid_argument("dataset labels must be binary (0 or 1)");
        }

        const double logit = compute_logit(dataset, sample, model);
        const double probability = sigmoid(logit);
        const double error = probability - static_cast<double>(label);
        result.mean_loss += binary_cross_entropy_from_logit(logit, label);
        result.bias_gradient += error;
        for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
            result.weight_gradient[feature] += error * dataset.feature(sample, feature);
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

void apply_sgd(Model& model, const BatchGradient& gradient, double learning_rate) {
    validate_model(model, model.weights.size());
    if (gradient.weight_gradient.size() != model.weights.size() || gradient.batch_size == 0) {
        throw std::invalid_argument("gradient dimensions and batch size must match the model");
    }
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0) {
        throw std::invalid_argument("learning rate must be finite and positive");
    }
    if (!std::isfinite(gradient.bias_gradient)) {
        throw std::invalid_argument("bias gradient must be finite");
    }

    Model updated = model;
    for (std::size_t feature = 0; feature < model.weights.size(); ++feature) {
        if (!std::isfinite(gradient.weight_gradient[feature])) {
            throw std::invalid_argument("weight gradients must be finite");
        }
        updated.weights[feature] -= learning_rate * gradient.weight_gradient[feature];
        if (!std::isfinite(updated.weights[feature])) {
            throw std::overflow_error("SGD update produced a non-finite weight");
        }
    }
    updated.bias -= learning_rate * gradient.bias_gradient;
    if (!std::isfinite(updated.bias)) {
        throw std::overflow_error("SGD update produced a non-finite bias");
    }
    model = std::move(updated);
}

double predict_probability(const Dataset& dataset,
                           std::size_t sample_index,
                           const Model& model) {
    validate_dataset_shape(dataset);
    validate_model(model, dataset.n_features);
    if (sample_index >= dataset.n_samples) {
        throw std::out_of_range("prediction sample index is out of range");
    }
    return sigmoid(compute_logit(dataset, sample_index, model));
}

std::uint8_t predict_label(const Dataset& dataset,
                           std::size_t sample_index,
                           const Model& model) {
    return predict_probability(dataset, sample_index, model) >= 0.5 ? 1 : 0;
}

} // namespace logreg
