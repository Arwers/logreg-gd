#pragma once

#include "logreg/model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace logreg {

enum class Backend {
    Sequential,
    OpenMP
};

struct RunConfig {
    std::uint64_t seed = 1;
    std::size_t n_samples = 1000;
    std::size_t n_features = 8;
    double learning_rate = 0.1;
    std::size_t batch_size = 32;
    std::size_t epochs = 20;
    double validation_accuracy_threshold = 0.9;
    bool early_stopping_enabled = false;
    std::size_t patience = 5;
    Backend backend = Backend::Sequential;
    int num_threads = 1;
    std::string best_model_json = "model_best.json";
    std::string last_model_json = "model_last.json";
    std::string history_csv = "history.csv";
    std::string measurements_csv = "measurements.csv";
    std::string data_csv;
};

struct EpochMetrics {
    std::size_t epoch = 0;
    double train_loss = 0.0;
    double validation_loss = 0.0;
    double validation_accuracy = 0.0;
    double core_seconds = 0.0;
    double full_epoch_seconds = 0.0;
    double cumulative_full_seconds = 0.0;
    bool quality_reached = false;
};

struct TrainingResult {
    Model best_model;
    Model last_model;
    std::size_t best_epoch = 0;
    std::vector<EpochMetrics> history;
    std::optional<double> time_to_quality_seconds;
    bool stopped_early = false;
};

using GradientComputer = std::function<BatchGradient(
    const Dataset&, const std::vector<std::size_t>&, const Model&)>;

// Testable training seam: only train and validation are accepted; test data is
// unavailable to checkpoint selection and early stopping by construction.
TrainingResult run_training(const Dataset& train,
                            const Dataset& validation,
                            const RunConfig& config,
                            const GradientComputer& compute_gradient);

std::string backend_name(Backend backend);
void validate_config(const RunConfig& config);

} // namespace logreg
