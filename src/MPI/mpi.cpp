#include "logreg/mpi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace logreg {
namespace {

using Clock = std::chrono::steady_clock;

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING]{};
        int length = 0;
        MPI_Error_string(code, message, &length);
        throw std::runtime_error(std::string(operation) + ": " + std::string(message, length));
    }
}

std::pair<int, int> row_range(int rows, int rank, int size) {
    const int base = rows / size;
    const int extra = rows % size;
    return {base * rank + std::min(rank, extra), base + (rank < extra ? 1 : 0)};
}

bool valid_dataset(const Dataset& data) {
    return data.n_samples > 0 && data.n_features > 0 &&
           data.n_samples <= static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                                 data.n_features &&
           data.n_features <= static_cast<std::size_t>(std::numeric_limits<int>::max() - 2) &&
           data.features.size() == data.n_samples * data.n_features &&
           data.labels.size() == data.n_samples &&
           std::all_of(data.features.begin(), data.features.end(), [](double value) {
               return std::isfinite(value);
           }) &&
           std::all_of(data.labels.begin(), data.labels.end(), [](auto label) { return label <= 1; });
}

} // namespace

MpiSession::MpiSession() {
    check_mpi(MPI_Init(nullptr, nullptr), "MPI_Init");
    try {
        check_mpi(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
        check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank_), "MPI_Comm_rank");
        check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &size_), "MPI_Comm_size");
        char host[MPI_MAX_PROCESSOR_NAME]{};
        int length = 0;
        check_mpi(MPI_Get_processor_name(host, &length), "MPI_Get_processor_name");
        char root_host[MPI_MAX_PROCESSOR_NAME]{};
        if (rank_ == 0) {
            std::copy_n(host, MPI_MAX_PROCESSOR_NAME, root_host);
        }
        check_mpi(MPI_Bcast(root_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD), "MPI_Bcast host");
        int remote = std::string(host, length) != root_host;
        check_mpi(MPI_Allreduce(MPI_IN_PLACE, &remote, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                  "MPI_Allreduce host locality");
        local_ = remote == 0;
    } catch (...) {
        abort(2);
        throw;
    }
}

MpiSession::~MpiSession() {
    MPI_Finalize();
}

void MpiSession::abort(int code) const {
    MPI_Abort(MPI_COMM_WORLD, code);
}

void MpiSession::root_action(const std::function<void()>& action) const {
    std::string error;
    if (rank_ == 0) {
        try {
            action();
        } catch (const std::exception& exception) {
            error = exception.what();
            if (error.empty()) {
                error = "rank zero operation failed";
            }
        }
    }
    int length = static_cast<int>(error.size());
    check_mpi(MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast status");
    if (length != 0) {
        error.resize(length);
        check_mpi(MPI_Bcast(error.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD), "MPI_Bcast error");
        throw std::runtime_error(error);
    }
}

double MpiSession::max_time(double seconds) const {
    check_mpi(MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
              "MPI_Allreduce elapsed time");
    return seconds;
}

MpiShard scatter_dataset(const Dataset* root_data, const MpiSession& mpi) {
    int dimensions[2]{};
    mpi.root_action([&] {
        if (root_data == nullptr || !valid_dataset(*root_data)) {
            throw std::invalid_argument("invalid MPI dataset or dataset exceeds Scatterv count limits");
        }
        dimensions[0] = static_cast<int>(root_data->n_samples);
        dimensions[1] = static_cast<int>(root_data->n_features);
    });
    check_mpi(MPI_Bcast(dimensions, 2, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast dimensions");
    const int rows = dimensions[0];
    const int width = dimensions[1];

    std::vector<int> counts, offsets, feature_counts, feature_offsets;
    if (mpi.rank() == 0) {
        for (int rank = 0; rank < mpi.size(); ++rank) {
            const auto [first, count] = row_range(rows, rank, mpi.size());
            counts.push_back(count);
            offsets.push_back(first);
            feature_counts.push_back(count * width);
            feature_offsets.push_back(first * width);
        }
    }

    const auto [first, count] = row_range(rows, mpi.rank(), mpi.size());
    MpiShard shard;
    shard.first_row = static_cast<std::size_t>(first);
    shard.total_rows = static_cast<std::size_t>(rows);
    shard.records.n_samples = static_cast<std::size_t>(count);
    shard.records.n_features = static_cast<std::size_t>(width);
    shard.records.features.resize(static_cast<std::size_t>(count * width));
    shard.records.labels.resize(static_cast<std::size_t>(count));
    const bool root = mpi.rank() == 0;
    double empty_feature = 0.0;
    std::uint8_t empty_label = 0;
    check_mpi(MPI_Scatterv(root ? root_data->features.data() : nullptr, feature_counts.data(),
                           feature_offsets.data(), MPI_DOUBLE,
                           count ? shard.records.features.data() : &empty_feature, count * width,
                           MPI_DOUBLE, 0, MPI_COMM_WORLD), "MPI_Scatterv features");
    check_mpi(MPI_Scatterv(root ? root_data->labels.data() : nullptr, counts.data(),
                           offsets.data(), MPI_UNSIGNED_CHAR,
                           count ? shard.records.labels.data() : &empty_label, count,
                           MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD), "MPI_Scatterv labels");
    return shard;
}

BatchGradient compute_batch_gradient_mpi(const MpiShard& train,
                                         const std::vector<std::size_t>& indices,
                                         const Model& model) {
    const std::size_t width = train.records.n_features;
    if (indices.empty() || model.weights.size() != width) {
        throw std::invalid_argument("MPI gradient requires a non-empty batch and matching model");
    }
    std::vector<double> sums(width + 2, 0.0);
    for (const auto index : indices) {
        if (index >= train.total_rows) {
            throw std::out_of_range("MPI global batch index is out of range");
        }
        if (index < train.first_row || index - train.first_row >= train.records.n_samples) {
            continue;
        }
        const auto row = index - train.first_row;
        const double* features = train.records.features.data() + row * width;
        double logit = model.bias;
        for (std::size_t column = 0; column < width; ++column) {
            logit += model.weights[column] * features[column];
        }
        const auto label = train.records.labels[row];
        const double error = sigmoid(logit) - label;
        for (std::size_t column = 0; column < width; ++column) {
            sums[column] += error * features[column];
        }
        sums[width] += error;
        sums[width + 1] += binary_cross_entropy_from_logit(logit, label);
    }

    check_mpi(MPI_Allreduce(MPI_IN_PLACE, sums.data(), static_cast<int>(sums.size()), MPI_DOUBLE,
                            MPI_SUM, MPI_COMM_WORLD), "MPI_Allreduce gradient and loss");
    const double scale = 1.0 / static_cast<double>(indices.size());
    BatchGradient result;
    result.batch_size = indices.size();
    result.bias_gradient = sums[width] * scale;
    result.mean_loss = sums[width + 1] * scale;
    sums.resize(width);
    for (double& value : sums) {
        value *= scale;
    }
    result.weight_gradient = std::move(sums);
    return result;
}

ValidationMetrics evaluate_mpi(const MpiShard& validation, const Model& model) {
    const auto totals = evaluate_totals(validation.records, model);
    // Scatterv bounds the count by INT_MAX, so conversion to double is exact.
    double sums[] = {totals.loss, static_cast<double>(totals.correct)};
    check_mpi(MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce validation");
    const auto rows = static_cast<double>(validation.total_rows);
    return {sums[0] / rows, sums[1] / rows};
}

TrainingResult run_training_mpi(const Dataset* root_train, const Dataset* root_validation,
                                const RunConfig& config, const MpiSession& mpi) {
    const auto train = scatter_dataset(root_train, mpi);
    const auto validation = scatter_dataset(root_validation, mpi);
    if (train.records.n_features != validation.records.n_features) {
        throw std::invalid_argument("train and validation feature counts must match");
    }
    Model model{std::vector<double>(train.records.n_features, 0.0), 0.0};
    TrainingSteps steps;
    steps.train_batch = [&](const auto& indices) {
        const auto start = Clock::now();
        const auto gradient = compute_batch_gradient_mpi(train, indices, model);
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        apply_sgd(model, gradient, config.learning_rate);
        return BatchStepMetrics{gradient.mean_loss, seconds};
    };
    steps.evaluate = [&] { return evaluate_mpi(validation, model); };
    steps.snapshot = [&] { return model; };
    steps.synchronize_epoch_times = [](double& core, double& full) {
        double seconds[] = {core, full};
        check_mpi(MPI_Allreduce(MPI_IN_PLACE, seconds, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
                  "MPI_Allreduce epoch times");
        core = seconds[0];
        full = seconds[1];
    };

    auto result = run_training_steps(train.total_rows, config, steps);
    result.execution_scope = mpi.local() ? "mpi-local" : "mpi-distributed";
    result.mpi_ranks = mpi.size();
    return result;
}

} // namespace logreg
