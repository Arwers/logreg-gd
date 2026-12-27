#pragma once

#include "logreg/model.hpp"

#include <cstddef>
#include <vector>

namespace logreg::test_fixture {

struct SgdReference {
    Dataset dataset;
    Model initial_model;
    std::vector<std::size_t> sample_indices;
    double expected_mean_loss;
    std::vector<double> expected_weight_gradient;
    double expected_bias_gradient;
    double learning_rate;
    Model expected_updated_model;
};

// Hand-computed at zero logits: labels are both zero, so p=0.5,
// mean dL/dw=(0.5*1 + 0.5*3)/2=1 and mean dL/db=0.5.
inline SgdReference make_sgd_reference() {
    Dataset dataset;
    dataset.n_samples = 2;
    dataset.n_features = 1;
    dataset.features = {1.0, 3.0};
    dataset.labels = {0, 0};
    return {dataset,
            Model{{0.0}, 0.0},
            {0, 1},
            0.69314718055994530942,
            {1.0},
            0.5,
            0.2,
            Model{{-0.2}, -0.1}};
}

} // namespace logreg::test_fixture
