#include "logreg/data.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void generated_dataset_is_repeatable_and_well_formed() {
    const auto first = logreg::generate_dataset(2000, 4, 17);
    const auto second = logreg::generate_dataset(2000, 4, 17);
    const auto another_seed = logreg::generate_dataset(2000, 4, 18);

    require(first.n_samples == 2000, "generator sample count");
    require(first.n_features == 4, "generator feature count");
    require(first.features.size() == first.n_samples * first.n_features,
            "row-major feature storage size");
    require(first.labels.size() == first.n_samples, "label storage size");
    require(first.features == second.features, "same seed must reproduce features");
    require(first.labels == second.labels, "same seed must reproduce labels");
    for (const auto label : first.labels) {
        require(label <= 1, "generated labels must be binary");
    }
    require(first.features != another_seed.features || first.labels != another_seed.labels,
            "different seeds should produce a different dataset");
    require(first.feature(10, 2) == first.features[10 * 4 + 2],
            "feature accessor must use row-major layout");

    bool out_of_range_rejected = false;
    try {
        (void)first.feature(first.n_samples, 0);
    } catch (const std::out_of_range&) {
        out_of_range_rejected = true;
    }
    require(out_of_range_rejected, "feature accessor must reject invalid indices");
}

void generator_rejects_empty_dimensions() {
    bool zero_samples_rejected = false;
    try {
        (void)logreg::generate_dataset(0, 2, 1);
    } catch (const std::invalid_argument&) {
        zero_samples_rejected = true;
    }
    require(zero_samples_rejected, "zero sample count must be rejected");

    bool zero_features_rejected = false;
    try {
        (void)logreg::generate_dataset(2, 0, 1);
    } catch (const std::invalid_argument&) {
        zero_features_rejected = true;
    }
    require(zero_features_rejected, "zero feature count must be rejected");

    const auto one_row = logreg::generate_dataset(1, 1, 9);
    require(one_row.n_samples == 1 && one_row.features.size() == 1 && one_row.labels.size() == 1,
            "one-row, one-feature generator case");
}

logreg::Dataset balanced_fixture() {
    logreg::Dataset dataset;
    dataset.n_samples = 40;
    dataset.n_features = 2;
    dataset.features.reserve(dataset.n_samples * dataset.n_features);
    dataset.labels.reserve(dataset.n_samples);
    for (std::size_t sample = 0; sample < dataset.n_samples; ++sample) {
        dataset.features.push_back(static_cast<double>(sample * sample));
        dataset.features.push_back(7.0); // Constant feature exercises scale=1.
        dataset.labels.push_back(static_cast<std::uint8_t>(sample % 2));
    }
    return dataset;
}

void split_is_stratified_disjoint_and_repeatable() {
    const auto source = balanced_fixture();
    const auto first = logreg::prepare_splits(source, 81);
    const auto second = logreg::prepare_splits(source, 81);

    require(first.train.n_samples == 28, "train split should contain 70 percent");
    require(first.validation.n_samples == 6, "validation split should contain 15 percent");
    require(first.test.n_samples == 6, "test split should contain 15 percent");
    require(first.train.features == second.train.features && first.train.labels == second.train.labels,
            "same seed must reproduce train split");
    require(first.validation.features == second.validation.features &&
                first.validation.labels == second.validation.labels,
            "same seed must reproduce validation split");
    require(first.test.features == second.test.features && first.test.labels == second.test.labels,
            "same seed must reproduce test split");

    const auto count_positive = [](const logreg::Dataset& split) {
        std::size_t count = 0;
        for (const auto label : split.labels) {
            count += label;
        }
        return count;
    };
    require(count_positive(first.train) == 14, "train class balance");
    require(count_positive(first.validation) == 3, "validation class balance");
    require(count_positive(first.test) == 3, "test class balance");

    std::set<double> ids;
    for (const auto* split : {&first.train, &first.validation, &first.test}) {
        for (std::size_t sample = 0; sample < split->n_samples; ++sample) {
            require(ids.insert(split->feature(sample, 0)).second,
                    "splits must not share a source example");
        }
    }
    require(ids.size() == source.n_samples, "every source example must be assigned once");
}

void standardizer_uses_train_only_and_handles_constant_feature() {
    const auto prepared = logreg::prepare_splits(balanced_fixture(), 81);
    for (std::size_t column = 0; column < prepared.train.n_features; ++column) {
        double mean = 0.0;
        for (std::size_t sample = 0; sample < prepared.train.n_samples; ++sample) {
            mean += prepared.train.feature(sample, column);
        }
        mean /= static_cast<double>(prepared.train.n_samples);
        require(std::abs(mean) < 1e-12, "standardized train feature mean must be zero");

        double variance = 0.0;
        for (std::size_t sample = 0; sample < prepared.train.n_samples; ++sample) {
            const double delta = prepared.train.feature(sample, column);
            variance += delta * delta;
        }
        variance /= static_cast<double>(prepared.train.n_samples);
        if (column == 0) {
            require(std::abs(variance - 1.0) < 1e-12,
                    "nonconstant train feature must have population variance one");
        } else {
            require(prepared.standardizer.scale[column] == 1.0,
                    "constant train feature must use scale one");
            for (std::size_t sample = 0; sample < prepared.train.n_samples; ++sample) {
                require(prepared.train.feature(sample, column) == 0.0,
                        "constant feature must standardize to zero");
            }
        }
    }

    // Validation/test are transformed with the train statistics, not fitted again.
    double validation_mean = 0.0;
    for (std::size_t sample = 0; sample < prepared.validation.n_samples; ++sample) {
        validation_mean += prepared.validation.feature(sample, 0);
    }
    validation_mean /= static_cast<double>(prepared.validation.n_samples);
    require(std::abs(validation_mean) > 1e-3,
            "validation should retain its offset under train-only scaling");
}

void split_rejects_classes_too_small_to_stratify() {
    for (const std::size_t rare_class_count : {1U, 2U}) {
        logreg::Dataset dataset;
        dataset.n_samples = 3 + rare_class_count;
        dataset.n_features = 1;
        dataset.features.resize(dataset.n_samples);
        dataset.labels.assign(3, 0);
        dataset.labels.insert(dataset.labels.end(), rare_class_count, 1);
        for (std::size_t sample = 0; sample < dataset.n_samples; ++sample) {
            dataset.features[sample] = static_cast<double>(sample);
        }

        bool rejected = false;
        try {
            (void)logreg::prepare_splits(dataset, 4);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected,
                "a class with fewer than three samples cannot appear in all three splits");
    }
}

void split_rejects_malformed_data() {
    auto dataset = balanced_fixture();
    dataset.features.pop_back();
    bool bad_shape_rejected = false;
    try {
        (void)logreg::prepare_splits(dataset, 2);
    } catch (const std::invalid_argument&) {
        bad_shape_rejected = true;
    }
    require(bad_shape_rejected, "mismatched feature storage must be rejected");

    dataset = balanced_fixture();
    dataset.features[3] = std::nan("");
    bool nonfinite_rejected = false;
    try {
        (void)logreg::prepare_splits(dataset, 2);
    } catch (const std::invalid_argument&) {
        nonfinite_rejected = true;
    }
    require(nonfinite_rejected, "non-finite features must be rejected");

    dataset = balanced_fixture();
    dataset.labels[0] = 2;
    bool nonbinary_rejected = false;
    try {
        (void)logreg::prepare_splits(dataset, 2);
    } catch (const std::invalid_argument&) {
        nonbinary_rejected = true;
    }
    require(nonbinary_rejected, "non-binary labels must be rejected");
}

} // namespace

int main() {
    try {
        generated_dataset_is_repeatable_and_well_formed();
        generator_rejects_empty_dimensions();
        split_is_stratified_disjoint_and_repeatable();
        standardizer_uses_train_only_and_handles_constant_feature();
        split_rejects_classes_too_small_to_stratify();
        split_rejects_malformed_data();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS: req1.1 data and preprocessing contract\n";
    return 0;
}
