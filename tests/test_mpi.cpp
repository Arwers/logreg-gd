#include "logreg/mpi.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= 1e-12,
            "MPI differs from sequential reference at tolerance 1e-12");
}

void compare_models(const logreg::Model& actual, const logreg::Model& expected) {
    require(actual.weights.size() == expected.weights.size(), "weight count");
    for (std::size_t column = 0; column < actual.weights.size(); ++column) {
        near(actual.weights[column], expected.weights[column]);
    }
    near(actual.bias, expected.bias);
}

void test_shards(const logreg::MpiSession& mpi) {
    const logreg::Dataset data{5, 2, {1, 3, 5, 7, 9, 2, 4, 6, 8, 10}, {0, 0, 1, 0, 1}};
    const auto shard = logreg::scatter_dataset(mpi.rank() == 0 ? &data : nullptr, mpi);
    const auto repeat = logreg::scatter_dataset(mpi.rank() == 0 ? &data : nullptr, mpi);
    require(shard.first_row == repeat.first_row &&
            shard.records.features == repeat.records.features &&
            shard.records.labels == repeat.records.labels, "repeatable scatter");
    int ownership[5]{};
    for (std::size_t local = 0; local < shard.records.n_samples; ++local) {
        const auto global = shard.first_row + local;
        ++ownership[global];
        require(shard.records.labels[local] == data.labels[global], "correct label on shard");
        for (std::size_t column = 0; column < data.n_features; ++column) {
            require(shard.records.feature(local, column) == data.feature(global, column),
                    "correct feature on shard");
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, ownership, 5, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    require(std::all_of(ownership, ownership + 5, [](int count) { return count == 1; }),
            "all rows assigned exactly once");

    logreg::Model actual{{0.1, -0.2}, 0.3};
    auto expected = actual;
    for (const auto& batch : std::vector<std::vector<std::size_t>>{{4, 0}, {1, 3}, {2}}) {
        const auto mpi_gradient = logreg::compute_batch_gradient_mpi(shard, batch, actual);
        const auto reference = logreg::compute_batch_gradient(data, batch, expected);
        require(mpi_gradient.batch_size == batch.size(), "global denominator");
        near(mpi_gradient.mean_loss, reference.mean_loss);
        near(mpi_gradient.bias_gradient, reference.bias_gradient);
        for (std::size_t column = 0; column < data.n_features; ++column) {
            near(mpi_gradient.weight_gradient[column], reference.weight_gradient[column]);
        }
        logreg::apply_sgd(actual, mpi_gradient, 0.1);
        logreg::apply_sgd(expected, reference, 0.1);
        compare_models(actual, expected);
        double root_model[] = {actual.bias, actual.weights[0], actual.weights[1]};
        MPI_Bcast(root_model, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        require(root_model[0] == actual.bias && root_model[1] == actual.weights[0] &&
                root_model[2] == actual.weights[1], "identical model on each rank after every step");
    }

    const logreg::Dataset tiny{2, 2, {-1, 1, 2, -3}, {0, 1}};
    const auto tiny_shard = logreg::scatter_dataset(mpi.rank() == 0 ? &tiny : nullptr, mpi);
    if (mpi.rank() >= 2) {
        require(tiny_shard.records.n_samples == 0, "N < ranks gives empty partitions");
    }
    const auto mpi_metrics = logreg::evaluate_mpi(tiny_shard, actual);
    const auto reference_metrics = logreg::evaluate_totals(tiny, expected);
    near(mpi_metrics.loss, reference_metrics.loss / 2.0);
    near(mpi_metrics.accuracy, static_cast<double>(reference_metrics.correct) / 2.0);
}

void test_training(const logreg::MpiSession& mpi) {
    const logreg::Dataset train{3, 2, {-2, -1, 1, 0, 3, 2}, {0, 1, 1}};
    const logreg::Dataset validation{2, 2, {-1, 1, 2, -1}, {0, 1}};
    const bool root = mpi.rank() == 0;
    logreg::RunConfig config;
    config.backend = logreg::Backend::Mpi;
    config.batch_size = 2;
    config.epochs = 5;
    config.seed = 44;
    config.validation_accuracy_threshold = 1.0;
    const auto actual = logreg::run_training_mpi(root ? &train : nullptr,
                                                 root ? &validation : nullptr, config, mpi);
    const auto expected = logreg::run_training(train, validation, config, logreg::compute_batch_gradient);
    require(actual.best_epoch == expected.best_epoch, "same checkpoint epoch");
    require(actual.mpi_ranks == mpi.size(), "MPI run metadata");
    require(actual.history.size() == expected.history.size(), "same epoch count");
    require(actual.time_to_quality_seconds.has_value() == expected.time_to_quality_seconds.has_value(),
            "same threshold result");
    compare_models(actual.last_model, expected.last_model);
    compare_models(actual.best_model, expected.best_model);
    for (std::size_t index = 0; index < actual.history.size(); ++index) {
        near(actual.history[index].train_loss, expected.history[index].train_loss);
        near(actual.history[index].validation_loss, expected.history[index].validation_loss);
        near(actual.history[index].validation_accuracy, expected.history[index].validation_accuracy);
        require(actual.history[index].core_seconds <= actual.history[index].full_epoch_seconds,
                "MPI full time includes core time on all ranks");
    }

    bool rejected = false;
    try {
        logreg::Dataset invalid;
        (void)logreg::scatter_dataset(root ? &invalid : nullptr, mpi);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "root error reported on every rank");
}

} // namespace

int main() {
    const logreg::MpiSession mpi;
    try {
        test_shards(mpi);
        test_training(mpi);
    } catch (const std::exception& error) {
        std::cerr << "Rank " << mpi.rank() << ": " << error.what() << '\n';
        mpi.abort(1);
        return 1;
    }
}
