#include "logreg/config.hpp"
#include "logreg/csv.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool same_data(const logreg::Dataset& first, const logreg::Dataset& second) {
    return first.n_features == second.n_features && first.n_samples == second.n_samples &&
           first.labels == second.labels && first.features == second.features;
}

void reject(const std::filesystem::path& path, const std::string& location) {
    try {
        (void)logreg::load_csv_dataset(path.u8string());
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        require(message.find(path.u8string()) != std::string::npos, "missing file path");
        require(message.find(location) != std::string::npos, "wrong error location");
        return;
    }
    throw std::runtime_error("invalid CSV accepted: " + path.string());
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        require(argc == 2, "missing fixture directory");
        const std::filesystem::path fixtures = argv[1];
        const auto csv = (fixtures / "valid.csv").u8string();
        const logreg::Dataset expected{6, 2, {-2.5, 10, -1, 8, 0, 6, 1.5, 4, 2, 2, 3, -0.5},
                                      {0, 0, 0, 1, 1, 1}};
        require(same_data(logreg::load_csv_dataset(csv), expected), "CSV row-major values");

        auto config = logreg::parse_cli({"--data-csv", csv, "--seed", "42"}).config;
        const auto result = logreg::load_run_splits(config);
        const auto reference = logreg::prepare_splits(expected, 42);
        const auto repeated = logreg::load_run_splits(config);
        require(config.n_samples == 6 && config.n_features == 2, "actual CSV dimensions");
        require(same_data(result.train, reference.train) &&
                same_data(result.validation, reference.validation) &&
                same_data(result.test, reference.test), "shared deterministic preprocessing");
        require(same_data(result.train, repeated.train) &&
                same_data(result.validation, repeated.validation) &&
                same_data(result.test, repeated.test) &&
                result.standardizer.mean == reference.standardizer.mean &&
                result.standardizer.scale == reference.standardizer.scale, "repeatability");

        const std::filesystem::path json = "req2_1_csv_config.json";
        logreg::write_config_json(json.string(), config);
        require(logreg::read_config_json(json.string()).data_csv == csv, "CSV config round trip");
        std::filesystem::remove(json);

        reject(fixtures / "empty.csv", "row 1, column 1");
        reject(fixtures / "header_only.csv", "row 2, column 1");
        reject(fixtures / "bad_header.csv", "row 1, column 2");
        reject(fixtures / "bad_feature.csv", "row 2, column 2");
        reject(fixtures / "missing_feature.csv", "row 2, column 2");
        reject(fixtures / "bad_label.csv", "row 2, column 2");
        reject(fixtures / "short_row.csv", "row 2, column 3");
        reject(fixtures / "long_row.csv", "row 2, column 3");
        reject(fixtures / "nan.csv", "row 2, column 1");
        reject(fixtures / "inf.csv", "row 2, column 1");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
