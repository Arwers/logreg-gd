#pragma once

#include "logreg/model.hpp"

#include <cstddef>
#include <vector>

namespace logreg {

// Computes one thread-local gradient per assigned range and combines them.
// Does not mutate model; num_threads must be positive.
BatchGradient compute_batch_gradient_openmp(const Dataset& dataset,
                                            const std::vector<std::size_t>& sample_indices,
                                            const Model& model,
                                            int num_threads);

// Computes/reduces one batch gradient and applies exactly one shared SGD update.
void train_batch_openmp(Model& model,
                        const Dataset& dataset,
                        const std::vector<std::size_t>& sample_indices,
                        double learning_rate,
                        int num_threads);

} // namespace logreg
