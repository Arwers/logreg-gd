#include "logreg/config.hpp"
#include "logreg/experiment.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void reject(const std::vector<std::string>& args) {
    try {
        (void)logreg::parse_cli(args);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid experiment configuration accepted");
}

std::vector<std::string> lines(const std::filesystem::path& path) {
    std::ifstream input(path);
    require(static_cast<bool>(input), "missing CSV export");
    std::vector<std::string> result;
    for (std::string line; std::getline(input, line);) {
        result.push_back(line);
    }
    return result;
}

void validation() {
    for (const auto* invalid : {"", "0,2", "2,2", "3,", ",3", "2,,3", "-1,2", "x,4"}) {
        reject({"--batch-sizes", invalid});
    }
    reject({"--batch-sizes", "2", "--batch-sizes", "3"});
    reject({"--batch-sizes", "2", "--repeats", "4"});
    reject({"--batch-sizes", "2", "--warmups", "0"});
    reject({"--experiment-dir", "unused"});
}

void test_export_and_fake_runner() {
    auto config = logreg::parse_cli({
        "--backend", "openmp", "--threads", "3", "--epochs", "3", "--seed", "42",
        "--validation-accuracy-threshold", "1", "--batch-sizes", "2,3", "--repeats", "5",
        "--warmups", "1"
    }).config;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::absolute("req2_4_export_" + std::to_string(suffix));
    config.experiment.output_dir = directory.u8string();
    logreg::PreparedSplits splits;
    splits.train = {4, 1, {0, 0, 0, 0}, {0, 1, 0, 1}};
    splits.validation = {2, 1, {0, 0}, {1, 1}};
    splits.test = {2, 1, {0, 0}, {0, 0}};
    std::vector<std::size_t> seen;
    std::vector<std::size_t> permutations[2];
    int measured = 0;
    const auto runs = logreg::run_batch_experiment(config, [&](const auto& point) {
        require(point.seed == config.seed && point.backend == config.backend &&
                point.num_threads == config.num_threads && point.epochs == config.epochs &&
                point.n_samples == config.n_samples && point.n_features == config.n_features &&
                point.patience == config.patience && point.learning_rate == config.learning_rate &&
                point.validation_accuracy_threshold == config.validation_accuracy_threshold,
                "only batch size can affect training configuration");
        seen.push_back(point.batch_size);
        std::vector<std::size_t> ordering;
        auto result = logreg::run_training(splits.train, splits.validation, point,
            [&](const auto&, const auto& indices, const auto&) {
                ordering.insert(ordering.end(), indices.begin(), indices.end());
                return logreg::BatchGradient{{0}, point.batch_size == 2 ? -0.5 : 0.5, 0.5,
                                             indices.size()};
            });
        auto& expected = permutations[point.batch_size - 2];
        if (expected.empty()) {
            expected = ordering;
        }
        require(expected == ordering, "order is deterministic across repeats");
        return result;
    }, [&](double) { return static_cast<double>(++measured); });

    require(seen.size() == 12 && runs.size() == 10, "one warmup and five runs per size");
    require(permutations[0] == permutations[1], "the same epoch permutation across sizes");
    for (std::size_t index = 0; index < seen.size(); ++index) {
        require(seen[index] == index % 2 + 2, "interleaved measurement order");
    }
    require(runs[0].result.time_to_quality_seconds == runs[0].result.history[0].full_epoch_seconds,
            "first attainment of threshold");
    require(!runs[1].result.time_to_quality_seconds.has_value(), "no fictitious time to quality");

    logreg::write_experiment_artifacts(config, splits, runs, 0.25);
    const auto summary = lines(directory / "summary.csv");
    require(summary.size() == 3 && summary[1].find("2,5,5,") == 0 &&
            summary[2].find("3,5,0,") == 0, "CSV summarizes repetitions, excluding warm-up");
    require(summary[1].find(",5,4,") != std::string::npos, "linear-interpolated median and IQR");
    require(summary[2].substr(summary[2].size() - 6) == ",6,4,,", "unreached threshold fields empty");
    const auto raw = lines(directory / "runs.csv");
    require(raw.size() == 11 && raw[1].find("openmp,,42,1000,8,3,0,128,2,1,") == 0,
            "one raw row per measured run with identity");
    const auto epoch_rows = lines(directory / "epochs.csv");
    require(epoch_rows.size() == 31 && epoch_rows[1].back() != ',' &&
            epoch_rows[2].back() == ',', "time to quality is exported only on the first hit");
    const auto test = lines(directory / "test_metrics.csv");
    require(test.size() == 2 && test[1].find(",128,2,1,") != std::string::npos &&
            test[1].back() == '0', "test evaluation uses the validation-selected model only");
    const auto loaded = logreg::read_config_json((directory / "config.json").u8string());
    require(loaded.experiment.batch_sizes == config.experiment.batch_sizes &&
            loaded.experiment.output_dir == config.experiment.output_dir &&
            loaded.experiment.repeats == 5 && loaded.experiment.warmups == 1, "JSON round trip");
    for (const auto* file : {"epochs.csv", "runs.csv", "summary.csv", "test_metrics.csv", "config.json"}) {
        std::filesystem::remove(directory / file);
    }
    std::filesystem::remove(directory);
}

} // namespace

int main() {
    try {
        validation();
        test_export_and_fake_runner();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
