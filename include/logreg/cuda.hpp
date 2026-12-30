#pragma once

#include "logreg/training.hpp"

#include <memory>

namespace logreg {

bool cuda_device_available();

class CudaTrainer {
public:
    CudaTrainer(const Model& initial_model, std::size_t capacity, int block_size);
    ~CudaTrainer();
    CudaTrainer(const CudaTrainer&) = delete;
    CudaTrainer& operator=(const CudaTrainer&) = delete;

    BatchStepMetrics step(const Dataset& dataset, const std::vector<std::size_t>& indices,
                          double learning_rate);
    ValidationMetrics evaluate(const Dataset& dataset);
    Model snapshot() const;
    BatchGradient read_last_gradient() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

TrainingResult run_training_cuda(const Dataset& train, const Dataset& validation,
                                 const RunConfig& config);

} // namespace logreg
