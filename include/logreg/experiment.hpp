#pragma once

#include "logreg/training.hpp"

namespace logreg {

struct ExperimentRun {
    std::size_t batch_size;
    std::size_t repetition;
    double wall_seconds;
    TrainingResult result;
};

using ExperimentRunner = std::function<TrainingResult(const RunConfig&)>;

std::vector<ExperimentRun> run_batch_experiment(
    const RunConfig& config, const ExperimentRunner& run,
    const std::function<double(double)>& synchronize_time = {});

void check_experiment_directory(const std::string& path);
void write_experiment_artifacts(const RunConfig& config, const PreparedSplits& splits,
                                const std::vector<ExperimentRun>& runs, double input_seconds);

} // namespace logreg
