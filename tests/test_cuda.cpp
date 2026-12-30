#include "logreg/config.hpp"
#include "logreg/cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected) {
    require(std::isfinite(actual) &&
            std::abs(actual - expected) <= 1e-11 + 1e-12 * std::abs(expected),
            "CUDA differs from sequential reference at tolerance 1e-11 + 1e-12 * abs(expected)");
}

void compare_models(const logreg::Model& actual, const logreg::Model& expected) {
    require(actual.weights.size() == expected.weights.size(), "weight dimensions");
    near(actual.bias, expected.bias);
    for (std::size_t column = 0; column < actual.weights.size(); ++column) {
        near(actual.weights[column], expected.weights[column]);
    }
}

void check_step(logreg::CudaTrainer& gpu, const logreg::Dataset& data,
                const std::vector<std::size_t>& indices, logreg::Model& reference) {
    const auto expected = logreg::compute_batch_gradient(data, indices, reference);
    const auto start = std::chrono::steady_clock::now();
    const auto step = gpu.step(data, indices, 0.1);
    const double full = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(step.core_seconds > 0.0 && step.core_seconds <= full,
            "synchronized kernel timing within the complete step");
    near(step.mean_loss, expected.mean_loss);
    const auto actual = gpu.read_last_gradient();
    require(actual.batch_size == indices.size(), "gradient uses actual batch size");
    require(actual.weight_gradient.size() == expected.weight_gradient.size(), "gradient dimensions");
    near(actual.bias_gradient, expected.bias_gradient);
    near(actual.mean_loss, expected.mean_loss);
    for (std::size_t column = 0; column < data.n_features; ++column) {
        near(actual.weight_gradient[column], expected.weight_gradient[column]);
    }
    logreg::apply_sgd(reference, expected, 0.1);
    compare_models(gpu.snapshot(), reference);
}

void test_batch_sizes() {
    for (const int block : {32, 128, 256}) {
        for (const std::size_t width : {1U, 3U, 33U}) {
            const auto capacity = static_cast<std::size_t>(block) + 1;
            const auto data = logreg::generate_dataset(capacity + 11, width, 243);
            logreg::Model reference{std::vector<double>(width, 0.02), -0.07};
            logreg::CudaTrainer gpu(reference, capacity, block);
            for (const auto count : {capacity - 2, capacity - 1, capacity, std::size_t{1}}) {
                std::vector<std::size_t> indices(count);
                std::iota(indices.rbegin(), indices.rend(), data.n_samples - count);
                check_step(gpu, data, indices, reference);
            }
            const auto actual = gpu.evaluate(data);
            const auto expected = logreg::evaluate_totals(data, reference);
            near(actual.loss, expected.loss / static_cast<double>(data.n_samples));
            near(actual.accuracy, static_cast<double>(expected.correct) /
                                  static_cast<double>(data.n_samples));
        }
    }

    const auto data = logreg::generate_dataset(4201, 3, 92);
    logreg::Model reference{{0.002, 0.006, -0.03}, 0.019};
    logreg::CudaTrainer gpu(reference, data.n_samples, 32);
    std::vector<std::size_t> indices(data.n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    check_step(gpu, data, indices, reference);
}

void test_extreme_logits_and_errors() {
    const logreg::Dataset data{4, 1, {-2.0, -1.0, 1.0, 2.0}, {0, 1, 0, 1}};
    logreg::Model reference{{1200.0}, -17.0};
    logreg::CudaTrainer gpu(reference, 4, 64);
    check_step(gpu, data, {0, 1, 2, 3}, reference);
    check_step(gpu, data, {3, 1}, reference);
    bool rejected = false;
    try {
        (void)gpu.step(data, {4}, 0.1);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    require(rejected, "CUDA rejects invalid sample index before upload");
    compare_models(gpu.snapshot(), reference);

    const double largest = std::numeric_limits<double>::max();
    const logreg::Dataset overflow{1, 2, {0.0, largest}, {1}};
    const logreg::Model zero{{0.0, 0.0}, 0.0};
    logreg::CudaTrainer overflowing_gpu(zero, 1, 32);
    rejected = false;
    try {
        (void)overflowing_gpu.step(overflow, {0}, largest);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "CUDA reports non-finite updates");
    compare_models(overflowing_gpu.snapshot(), zero);
}

void test_training_and_config() {
    const auto splits = logreg::prepare_splits(logreg::generate_dataset(73, 7, 45), 45);
    const auto config = logreg::parse_cli(
        {"--backend", "cuda", "--cuda-block-size", "64", "--batch-size", "9", "--epochs", "5"}).config;
    require(config.backend == logreg::Backend::Cuda && config.cuda_block_size == 64,
            "CUDA CLI configuration");
    bool rejected = false;
    try {
        (void)logreg::parse_cli({"--cuda-block-size", "33"});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid CUDA block size rejected");
    const auto actual = logreg::run_training_cuda(splits.train, splits.validation, config);
    const auto expected = logreg::run_training(splits.train, splits.validation, config,
                                               logreg::compute_batch_gradient);
    require(actual.best_epoch == expected.best_epoch, "validation checkpoint epoch");
    require(actual.time_to_quality_seconds.has_value() == expected.time_to_quality_seconds.has_value(),
            "quality threshold result");
    compare_models(actual.last_model, expected.last_model);
    compare_models(actual.best_model, expected.best_model);
    for (std::size_t epoch = 0; epoch < expected.history.size(); ++epoch) {
        near(actual.history[epoch].train_loss, expected.history[epoch].train_loss);
        near(actual.history[epoch].validation_loss, expected.history[epoch].validation_loss);
        near(actual.history[epoch].validation_accuracy, expected.history[epoch].validation_accuracy);
        require(actual.history[epoch].core_seconds > 0.0 &&
                actual.history[epoch].full_epoch_seconds > actual.history[epoch].core_seconds,
                "full epoch includes transfers and synchronized kernel time");
    }
}

} // namespace

int main(int argc, char* argv[]) {
    if (!logreg::cuda_device_available()) {
        std::cout << "A usable CUDA GPU is required\n";
        return 77;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--probe") {
        return 0;
    }
    try {
        test_batch_sizes();
        test_extreme_logits_and_errors();
        test_training_and_config();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
