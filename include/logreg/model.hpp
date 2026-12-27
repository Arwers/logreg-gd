#pragma once

#include "logreg/data.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace logreg {

struct Model {
    std::vector<double> weights;
    double bias = 0.0;
};

struct BatchGradient {
    std::vector<double> weight_gradient;
    double bias_gradient = 0.0;
    double mean_loss = 0.0;
    std::size_t batch_size = 0;
};

double sigmoid(double logit);
double binary_cross_entropy_from_logit(double logit, std::uint8_t label);

BatchGradient compute_batch_gradient(const Dataset& dataset,
                                     const std::vector<std::size_t>& sample_indices,
                                     const Model& model);

void apply_sgd(Model& model, const BatchGradient& gradient, double learning_rate);

double predict_probability(const Dataset& dataset,
                           std::size_t sample_index,
                           const Model& model);
std::uint8_t predict_label(const Dataset& dataset,
                           std::size_t sample_index,
                           const Model& model);

} // namespace logreg
