#include "logreg/training.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace logreg {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t training_seed(std::uint64_t seed) {
    std::uint64_t value = seed ^ 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

void validate_dataset(const Dataset& dataset, const char* name) {
    if (dataset.n_samples == 0 || dataset.n_features == 0 ||
        dataset.n_samples > std::numeric_limits<std::size_t>::max() / dataset.n_features ||
        dataset.features.size() != dataset.n_samples * dataset.n_features ||
        dataset.labels.size() != dataset.n_samples) {
        throw std::invalid_argument(std::string(name) + " dataset has invalid dimensions/storage");
    }
    for (const double value : dataset.features) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " features must be finite");
        }
    }
    for (const std::uint8_t label : dataset.labels) {
        if (label > 1) {
            throw std::invalid_argument(std::string(name) + " labels must be binary");
        }
    }
}

double elapsed_seconds(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double>(finish - start).count();
}

} // namespace

EvaluationTotals evaluate_totals(const Dataset& dataset, const Model& model) {
    EvaluationTotals totals;
    for (std::size_t sample = 0; sample < dataset.n_samples; ++sample) {
        double logit = model.bias;
        for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
            logit += model.weights[feature] * dataset.feature(sample, feature);
        }
        const auto label = dataset.labels[sample];
        totals.loss += binary_cross_entropy_from_logit(logit, label);
        totals.correct += (sigmoid(logit) >= 0.5 ? 1U : 0U) == label ? 1U : 0U;
    }
    return totals;
}

std::string backend_name(Backend backend) {
    switch (backend) {
    case Backend::Sequential:
        return "sequential";
    case Backend::OpenMP:
        return "openmp";
    case Backend::Mpi:
        return "mpi";
    case Backend::Cuda:
        return "cuda";
    }
    throw std::invalid_argument("unsupported training backend");
}

bool valid_cuda_block_size(int threads) {
    return threads >= 32 && threads <= 1024 && (threads & (threads - 1)) == 0;
}

void validate_config(const RunConfig& config) {
    if ((config.data_csv.empty() && (config.n_samples == 0 || config.n_features == 0)) ||
        config.batch_size == 0 || config.epochs == 0) {
        throw std::invalid_argument("sample, feature, batch, and epoch counts must be positive");
    }
    if (!std::isfinite(config.learning_rate) || config.learning_rate <= 0.0) {
        throw std::invalid_argument("learning rate must be finite and positive");
    }
    if (!std::isfinite(config.validation_accuracy_threshold) ||
        config.validation_accuracy_threshold < 0.0 ||
        config.validation_accuracy_threshold > 1.0) {
        throw std::invalid_argument("validation accuracy threshold must be in [0, 1]");
    }
    if (config.patience == 0) {
        throw std::invalid_argument("patience must be positive");
    }
    if (config.num_threads <= 0) {
        throw std::invalid_argument("thread count must be positive");
    }
    if (!valid_cuda_block_size(config.cuda_block_size)) {
        throw std::invalid_argument("CUDA block size must be a power of two in [32, 1024]");
    }
    if (config.experiment.repeats < 5 || config.experiment.warmups < 1 ||
        config.experiment.output_dir.empty()) {
        throw std::invalid_argument("experiment requires at least five repeats, one warmup, and an output directory");
    }
    std::set<std::size_t> batch_sizes;
    for (const auto size : config.experiment.batch_sizes) {
        if (size == 0 || !batch_sizes.insert(size).second) {
            throw std::invalid_argument("experiment batch sizes must be positive and unique");
        }
    }
    if (config.best_model_json.empty() || config.last_model_json.empty() ||
        config.history_csv.empty() || config.measurements_csv.empty()) {
        throw std::invalid_argument("artifact paths must be non-empty");
    }
    (void)backend_name(config.backend);
}

TrainingResult run_training(const Dataset& train,
                            const Dataset& validation,
                            const RunConfig& config,
                            const GradientComputer& compute_gradient) {
    validate_config(config);
    validate_dataset(train, "train");
    validate_dataset(validation, "validation");
    if (train.n_features != validation.n_features) {
        throw std::invalid_argument("train and validation feature counts must match");
    }
    if (!compute_gradient) {
        throw std::invalid_argument("gradient computer must be provided");
    }

    Model model{std::vector<double>(train.n_features, 0.0), 0.0};
    TrainingSteps steps;
    steps.train_batch = [&](const auto& indices) {
        const auto start = Clock::now();
        const auto gradient = compute_gradient(train, indices, model);
        const double seconds = elapsed_seconds(start, Clock::now());
        if (gradient.batch_size != indices.size()) {
            throw std::invalid_argument("gradient computer returned a mismatched batch size");
        }
        apply_sgd(model, gradient, config.learning_rate);
        return BatchStepMetrics{gradient.mean_loss, seconds};
    };
    steps.evaluate = [&] {
        const auto totals = evaluate_totals(validation, model);
        const auto count = static_cast<double>(validation.n_samples);
        return ValidationMetrics{totals.loss / count, static_cast<double>(totals.correct) / count};
    };
    steps.snapshot = [&] { return model; };
    return run_training_steps(train.n_samples, config, steps);
}

TrainingResult run_training_steps(std::size_t n_train,
                                  const RunConfig& config,
                                  const TrainingSteps& steps) {
    validate_config(config);
    if (n_train == 0 || !steps.train_batch || !steps.evaluate || !steps.snapshot) {
        throw std::invalid_argument("non-empty training data and complete training steps required");
    }
    TrainingResult result;
    std::vector<std::size_t> order(n_train);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuffle_engine(training_seed(config.seed));
    double best_accuracy = -1.0;
    std::size_t epochs_without_improvement = 0;
    double cumulative_full_seconds = 0.0;

    for (std::size_t epoch = 0; epoch < config.epochs; ++epoch) {
        const auto full_start = Clock::now();
        std::shuffle(order.begin(), order.end(), shuffle_engine);
        double weighted_train_loss = 0.0;
        double core_seconds = 0.0;

        for (std::size_t start = 0; start < order.size();) {
            const std::size_t end = start + std::min(config.batch_size, order.size() - start);
            const std::vector<std::size_t> indices(
                order.begin() + static_cast<std::ptrdiff_t>(start),
                order.begin() + static_cast<std::ptrdiff_t>(end));
            const auto batch = steps.train_batch(indices);
            core_seconds += batch.core_seconds;
            weighted_train_loss += batch.mean_loss * static_cast<double>(indices.size());
            start = end;
        }

        const auto validation = steps.evaluate();
        const bool improved = validation.accuracy > best_accuracy;
        if (improved) {
            best_accuracy = validation.accuracy;
            result.best_model = steps.snapshot();
            result.best_epoch = epoch + 1;
            epochs_without_improvement = 0;
        } else {
            ++epochs_without_improvement;
        }
        const bool should_stop = config.early_stopping_enabled &&
                                 epochs_without_improvement >= config.patience;
        if (should_stop || epoch + 1 == config.epochs) {
            result.last_model = improved ? result.best_model : steps.snapshot();
        }

        double full_epoch_seconds = elapsed_seconds(full_start, Clock::now());
        if (steps.synchronize_epoch_times) {
            steps.synchronize_epoch_times(core_seconds, full_epoch_seconds);
        }
        cumulative_full_seconds += full_epoch_seconds;

        const bool quality_reached =
            validation.accuracy >= config.validation_accuracy_threshold;
        if (quality_reached && !result.time_to_quality_seconds.has_value()) {
            result.time_to_quality_seconds = cumulative_full_seconds;
        }

        EpochMetrics metrics;
        metrics.epoch = epoch + 1;
        metrics.train_loss = weighted_train_loss / static_cast<double>(n_train);
        metrics.validation_loss = validation.loss;
        metrics.validation_accuracy = validation.accuracy;
        metrics.core_seconds = core_seconds;
        metrics.full_epoch_seconds = full_epoch_seconds;
        metrics.cumulative_full_seconds = cumulative_full_seconds;
        metrics.quality_reached = quality_reached;
        result.history.push_back(metrics);
        if (should_stop) {
            result.stopped_early = epoch + 1 < config.epochs;
            break;
        }
    }
    return result;
}

} // namespace logreg
