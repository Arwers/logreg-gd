#include "logreg/model.hpp"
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

logreg::Dataset small_dataset() {
    logreg::Dataset dataset;
    dataset.n_samples = 3;
    dataset.n_features = 2;
    dataset.features = {1.0, -0.5, -1.5, 2.0, 0.3, 1.2};
    dataset.labels = {0, 1, 1};
    return dataset;
}

double batch_loss(const logreg::Dataset& data,
                  const std::vector<std::size_t>& indices,
                  const logreg::Model& model) {
    return logreg::compute_batch_gradient(data, indices, model).mean_loss;
}

void sigmoid_and_binary_cross_entropy_are_stable_for_extreme_logits() {
    require_near(logreg::sigmoid(1000.0), 1.0, 0.0, "sigmoid(+1000)");
    require_near(logreg::sigmoid(-1000.0), 0.0, 0.0, "sigmoid(-1000)");
    require(std::isfinite(logreg::binary_cross_entropy_from_logit(1000.0, 1)),
            "BCE(+1000, positive) must be finite");
    require(std::isfinite(logreg::binary_cross_entropy_from_logit(1000.0, 0)),
            "BCE(+1000, negative) must be finite");
    require(std::isfinite(logreg::binary_cross_entropy_from_logit(-1000.0, 1)),
            "BCE(-1000, positive) must be finite");
    require(std::isfinite(logreg::binary_cross_entropy_from_logit(-1000.0, 0)),
            "BCE(-1000, negative) must be finite");
    require_near(logreg::binary_cross_entropy_from_logit(1000.0, 1), 0.0, 0.0,
                 "correct extreme prediction loss");
    require_near(logreg::binary_cross_entropy_from_logit(1000.0, 0), 1000.0, 1e-12,
                 "incorrect extreme prediction loss");
    require_near(logreg::binary_cross_entropy_from_logit(-1000.0, 0), 0.0, 0.0,
                 "correct negative extreme prediction loss");
    require_near(logreg::binary_cross_entropy_from_logit(-1000.0, 1), 1000.0, 1e-12,
                 "incorrect negative extreme prediction loss");
}

void batch_gradient_matches_finite_differences() {
    const auto data = small_dataset();
    const std::vector<std::size_t> indices{0, 1, 2};
    logreg::Model model{{0.25, -0.4}, 0.15};
    const auto gradient = logreg::compute_batch_gradient(data, indices, model);
    constexpr double epsilon = 1e-6;
    constexpr double tolerance = 2e-8;

    for (std::size_t weight = 0; weight < model.weights.size(); ++weight) {
        auto plus = model;
        auto minus = model;
        plus.weights[weight] += epsilon;
        minus.weights[weight] -= epsilon;
        const double finite_difference =
            (batch_loss(data, indices, plus) - batch_loss(data, indices, minus)) /
            (2.0 * epsilon);
        require_near(gradient.weight_gradient[weight], finite_difference, tolerance,
                     "weight gradient must match central finite difference");
    }

    auto plus = model;
    auto minus = model;
    plus.bias += epsilon;
    minus.bias -= epsilon;
    const double finite_difference =
        (batch_loss(data, indices, plus) - batch_loss(data, indices, minus)) /
        (2.0 * epsilon);
    require_near(gradient.bias_gradient, finite_difference, tolerance,
                 "bias gradient must match central finite difference");
}

void batch_gradient_uses_mean_and_sgd_updates_once_including_bias() {
    const auto fixture = logreg::test_fixture::make_sgd_reference();
    auto model = fixture.initial_model;

    const auto gradient = logreg::compute_batch_gradient(
        fixture.dataset, fixture.sample_indices, model);
    require_near(gradient.mean_loss, fixture.expected_mean_loss, 1e-15,
                 "hand-computed mean loss");
    require_near(gradient.weight_gradient[0], fixture.expected_weight_gradient[0], 1e-15,
                 "hand-computed mean weight gradient");
    require_near(gradient.bias_gradient, fixture.expected_bias_gradient, 1e-15,
                 "hand-computed mean bias gradient");
    require(gradient.batch_size == fixture.sample_indices.size(), "gradient records batch size");

    logreg::apply_sgd(model, gradient, fixture.learning_rate);
    require_near(model.weights[0], fixture.expected_updated_model.weights[0], 1e-15,
                 "single shared weight update");
    require_near(model.bias, fixture.expected_updated_model.bias, 1e-15,
                 "single shared bias update");
}

void one_example_and_incomplete_batch_use_their_own_size() {
    const auto data = small_dataset();
    const std::vector<std::size_t> one_example{2};
    const logreg::Model zero_model{{0.0, 0.0}, 0.0};
    const auto gradient = logreg::compute_batch_gradient(data, one_example, zero_model);
    require(gradient.batch_size == 1, "one-example batch size");
    require_near(gradient.mean_loss, std::log(2.0), 1e-15, "one-example loss");
    require_near(gradient.weight_gradient[0], -0.15, 1e-15,
                 "one-example gradient uses its own batch denominator");
    require_near(gradient.weight_gradient[1], -0.6, 1e-15,
                 "one-example gradient second feature");
    require_near(gradient.bias_gradient, -0.5, 1e-15, "one-example bias gradient");
}

void gradient_has_no_l2_term_and_prediction_uses_threshold_point_five() {
    logreg::Dataset data;
    data.n_samples = 1;
    data.n_features = 1;
    data.features = {0.0};
    data.labels = {0};
    logreg::Model model{{5.0}, 0.0};
    const auto gradient = logreg::compute_batch_gradient(data, {0}, model);
    require_near(gradient.weight_gradient[0], 0.0, 0.0,
                 "zero feature gives no weight gradient (no L2 term)");
    require_near(logreg::predict_probability(data, 0, logreg::Model{{0.0}, 0.0}), 0.5, 0.0,
                 "zero logit probability");
    require(logreg::predict_label(data, 0, logreg::Model{{0.0}, 0.0}) == 1,
            "probability equal to 0.5 belongs to positive class");
}

void invalid_batch_and_learning_rate_are_rejected() {
    const auto data = small_dataset();
    const logreg::Model model{{0.0, 0.0}, 0.0};

    bool empty_rejected = false;
    try {
        (void)logreg::compute_batch_gradient(data, {}, model);
    } catch (const std::invalid_argument&) {
        empty_rejected = true;
    }
    require(empty_rejected, "empty batch must be rejected");

    bool index_rejected = false;
    try {
        (void)logreg::compute_batch_gradient(data, {data.n_samples}, model);
    } catch (const std::out_of_range&) {
        index_rejected = true;
    }
    require(index_rejected, "out-of-range batch index must be rejected");

    const auto gradient = logreg::compute_batch_gradient(data, {0}, model);
    bool rate_rejected = false;
    try {
        auto unchanged = model;
        logreg::apply_sgd(unchanged, gradient, 0.0);
    } catch (const std::invalid_argument&) {
        rate_rejected = true;
    }
    require(rate_rejected, "non-positive learning rate must be rejected");
}

} // namespace

int main() {
    try {
        sigmoid_and_binary_cross_entropy_are_stable_for_extreme_logits();
        batch_gradient_matches_finite_differences();
        batch_gradient_uses_mean_and_sgd_updates_once_including_bias();
        one_example_and_incomplete_batch_use_their_own_size();
        gradient_has_no_l2_term_and_prediction_uses_threshold_point_five();
        invalid_batch_and_learning_rate_are_rejected();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS: req1.2 model and sequential SGD contract\n";
    return 0;
}
