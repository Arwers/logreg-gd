#include "logreg/openmp.hpp"
#include "fixtures/sgd_reference.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
    }
}

void require_gradients_near(const logreg::BatchGradient& actual,
                            const logreg::BatchGradient& expected,
                            double tolerance) {
    require(actual.weight_gradient.size() == expected.weight_gradient.size(),
            "weight gradient dimension");
    require(actual.batch_size == expected.batch_size, "batch size");
    require_near(actual.mean_loss, expected.mean_loss, tolerance, "mean loss");
    require_near(actual.bias_gradient, expected.bias_gradient, tolerance, "bias gradient");
    for (std::size_t feature = 0; feature < actual.weight_gradient.size(); ++feature) {
        require_near(actual.weight_gradient[feature], expected.weight_gradient[feature], tolerance,
                     "weight gradient");
    }
}

logreg::Dataset non_divisible_fixture() {
    logreg::Dataset dataset;
    dataset.n_samples = 5;
    dataset.n_features = 2;
    dataset.features = {1, 0, 0, 1, 1, 1, -1, 2, 3, -2};
    dataset.labels = {0, 1, 1, 0, 1};
    return dataset;
}

void openmp_gradient_matches_sequential_reference_for_thread_counts() {
    const auto fixture = logreg::test_fixture::make_sgd_reference();
    const auto expected = logreg::compute_batch_gradient(
        fixture.dataset, fixture.sample_indices, fixture.initial_model);
    for (const int threads : {1, 2, 8}) {
        const auto actual = logreg::compute_batch_gradient_openmp(
            fixture.dataset, fixture.sample_indices, fixture.initial_model, threads);
        require_gradients_near(actual, expected, 1e-14);
    }

    const auto data = non_divisible_fixture();
    const std::vector<std::size_t> indices{0, 1, 2, 3, 4};
    const logreg::Model model{{0.1, -0.3}, 0.2};
    const auto sequential = logreg::compute_batch_gradient(data, indices, model);
    const auto parallel = logreg::compute_batch_gradient_openmp(data, indices, model, 2);
    require_gradients_near(parallel, sequential, 1e-14);
}

void openmp_handles_zero_gradient_and_repeated_runs() {
    logreg::Dataset data;
    data.n_samples = 2;
    data.n_features = 2;
    data.features = {0, 0, 0, 0};
    data.labels = {0, 1};
    const std::vector<std::size_t> indices{0, 1};
    const logreg::Model model{{0.4, -0.2}, 0.0};

    const auto expected = logreg::compute_batch_gradient(data, indices, model);
    const auto first = logreg::compute_batch_gradient_openmp(data, indices, model, 4);
    const auto second = logreg::compute_batch_gradient_openmp(data, indices, model, 4);
    require_gradients_near(first, expected, 0.0);
    require_gradients_near(second, first, 0.0);
    require_near(first.weight_gradient[0], 0.0, 0.0, "zero gradient feature 0");
    require_near(first.weight_gradient[1], 0.0, 0.0, "zero gradient feature 1");
    require_near(first.bias_gradient, 0.0, 0.0, "balanced zero-feature bias gradient");
}

void openmp_applies_one_shared_update_and_rejects_bad_thread_count() {
    const auto fixture = logreg::test_fixture::make_sgd_reference();
    auto model = fixture.initial_model;
    logreg::train_batch_openmp(model, fixture.dataset, fixture.sample_indices,
                               fixture.learning_rate, 8);
    require_near(model.weights[0], fixture.expected_updated_model.weights[0], 1e-15,
                 "OpenMP applies one weight update after reduction");
    require_near(model.bias, fixture.expected_updated_model.bias, 1e-15,
                 "OpenMP applies one bias update after reduction");

    bool rejected = false;
    try {
        (void)logreg::compute_batch_gradient_openmp(
            fixture.dataset, fixture.sample_indices, fixture.initial_model, 0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "non-positive thread count must be rejected");

    auto invalid_data = fixture.dataset;
    invalid_data.features[0] = std::nan("");
    bool non_finite_rejected = false;
    try {
        (void)logreg::compute_batch_gradient_openmp(
            invalid_data, fixture.sample_indices, fixture.initial_model, 2);
    } catch (const std::invalid_argument&) {
        non_finite_rejected = true;
    }
    require(non_finite_rejected, "non-finite feature must be rejected after parallel work");
}

} // namespace

int main() {
    try {
        openmp_gradient_matches_sequential_reference_for_thread_counts();
        openmp_handles_zero_gradient_and_repeated_runs();
        openmp_applies_one_shared_update_and_rejects_bad_thread_count();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS: req1.3 OpenMP gradient reduction contract\n";
    return 0;
}
