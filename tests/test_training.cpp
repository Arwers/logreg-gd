#include "logreg/config.hpp"
#include "logreg/training.hpp"

#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

logreg::Dataset make_dataset(const std::vector<double>& features,
                             const std::vector<std::uint8_t>& labels) {
    logreg::Dataset data;
    data.n_samples = labels.size();
    data.n_features = 1;
    data.features = features;
    data.labels = labels;
    return data;
}

logreg::GradientComputer reference_gradient() {
    return [](const logreg::Dataset& data,
              const std::vector<std::size_t>& indices,
              const logreg::Model& model) {
        return logreg::compute_batch_gradient(data, indices, model);
    };
}

logreg::RunConfig small_config() {
    logreg::RunConfig config;
    config.seed = 44;
    config.n_samples = 5;
    config.n_features = 1;
    config.learning_rate = 0.1;
    config.batch_size = 3;
    config.epochs = 2;
    config.validation_accuracy_threshold = 0.0;
    return config;
}

void training_shuffles_deterministically_and_keeps_incomplete_batch() {
    const auto train = make_dataset({-2, -1, 0, 1, 2}, {0, 0, 1, 1, 1});
    const auto validation = make_dataset({-1, 1}, {0, 1});
    const auto config = small_config();
    std::vector<std::vector<std::size_t>> first_batches;
    std::vector<std::vector<std::size_t>> second_batches;

    const auto first = logreg::run_training(
        train, validation, config,
        [&](const auto& data, const auto& indices, const auto& model) {
            first_batches.push_back(indices);
            return logreg::compute_batch_gradient(data, indices, model);
        });
    const auto second = logreg::run_training(
        train, validation, config,
        [&](const auto& data, const auto& indices, const auto& model) {
            second_batches.push_back(indices);
            return logreg::compute_batch_gradient(data, indices, model);
        });

    require(first.history.size() == config.epochs, "fixed epoch count");
    require(first_batches == second_batches, "same seed must reproduce every shuffled batch");
    require(first_batches.size() == 4, "two batches are used per epoch");
    require(first_batches[0].size() == 3 && first_batches[1].size() == 2,
            "last batch is kept at its smaller size");
    require(first_batches[2].size() == 3 && first_batches[3].size() == 2,
            "incomplete batch is kept on every epoch");
    require(first.time_to_quality_seconds.has_value(), "quality threshold is recorded");
    require(first.history[0].quality_reached, "first epoch reaches the configured threshold");
}

void early_stopping_patience_and_disabled_mode_are_correct() {
    const auto train = make_dataset({0, 0}, {0, 1});
    const auto validation = make_dataset({0, 0}, {1, 1});
    auto config = small_config();
    config.epochs = 7;
    config.early_stopping_enabled = true;
    config.patience = 2;

    const auto stopped = logreg::run_training(train, validation, config, reference_gradient());
    require(stopped.stopped_early, "early stopping should activate after patience");
    require(stopped.history.size() == 3, "patience counts consecutive non-improving epochs");
    require(stopped.best_epoch == 1, "accuracy ties retain the earlier checkpoint");

    config.early_stopping_enabled = false;
    const auto full = logreg::run_training(train, validation, config, reference_gradient());
    require(!full.stopped_early, "disabled early stopping stays disabled");
    require(full.history.size() == config.epochs, "disabled mode completes all epochs");
}

void best_checkpoint_is_distinct_from_last_model_when_validation_falls() {
    const auto train = make_dataset({0}, {0});
    const auto validation = make_dataset({0, 0}, {0, 0});
    auto config = small_config();
    config.batch_size = 1;
    config.epochs = 2;
    config.learning_rate = 1.0;
    const auto controlled_gradient = [](const auto&, const auto& indices, const auto& model) {
        logreg::BatchGradient gradient;
        gradient.weight_gradient = {0.0};
        gradient.bias_gradient = model.bias < 0.0 ? -2.0 : 1.0;
        gradient.mean_loss = 0.5;
        gradient.batch_size = indices.size();
        return gradient;
    };

    const auto result = logreg::run_training(train, validation, config, controlled_gradient);
    require(result.best_epoch == 1, "first best checkpoint is retained");
    require_near(result.best_model.bias, -1.0, 0.0, "best model snapshot");
    require_near(result.last_model.bias, 1.0, 0.0, "last model snapshot");
}

void config_and_model_json_round_trip_and_cli_config_is_exclusive() {
    const auto base = std::filesystem::temp_directory_path() / "logreg-req1_4-config.json";
    const auto model_path = std::filesystem::temp_directory_path() / "logreg-req1_4-model.json";
    auto config = small_config();
    config.backend = logreg::Backend::OpenMP;
    config.num_threads = 3;
    config.early_stopping_enabled = true;
    config.patience = 4;
    config.best_model_json = model_path.string();
    logreg::write_config_json(base.string(), config);
    const auto loaded = logreg::read_config_json(base.string());
    require(loaded.seed == config.seed && loaded.batch_size == config.batch_size &&
                loaded.backend == config.backend && loaded.num_threads == config.num_threads &&
                loaded.early_stopping_enabled == config.early_stopping_enabled &&
                loaded.patience == config.patience &&
                loaded.best_model_json == config.best_model_json,
            "config JSON round trip");

    const auto cli = logreg::parse_cli({"--config", base.string()});
    require(cli.config.backend == logreg::Backend::OpenMP, "CLI loads selected config");
    bool conflict_rejected = false;
    try {
        (void)logreg::parse_cli({"--config", base.string(), "--seed", "9"});
    } catch (const std::invalid_argument&) {
        conflict_rejected = true;
    }
    require(conflict_rejected, "config mode rejects CLI overrides");

    const auto save_options = logreg::parse_cli(
        {"--save-config", base.string(), "--seed", "91", "--epochs", "3"});
    require(save_options.save_config_only && save_options.config.seed == 91 &&
                save_options.config.epochs == 3,
            "CLI can prepare a saved configuration without running training");
    const auto incomplete = std::filesystem::temp_directory_path() / "logreg-req1_4-incomplete.json";
    {
        std::ofstream output(incomplete);
        output << "{\"seed\": 7}";
    }
    bool incomplete_rejected = false;
    try {
        (void)logreg::read_config_json(incomplete.string());
    } catch (const std::invalid_argument&) {
        incomplete_rejected = true;
    }
    require(incomplete_rejected, "incomplete JSON config must be rejected");

    const logreg::Model model{{0.25, -2.0}, 0.5};
    logreg::write_model_json(model_path.string(), model);
    const auto loaded_model = logreg::read_model_json(model_path.string());
    require(loaded_model.weights == model.weights && loaded_model.bias == model.bias,
            "model JSON round trip");
    std::filesystem::remove(base);
    std::filesystem::remove(incomplete);
    std::filesystem::remove(model_path);
}

void artifacts_have_expected_csv_schema_and_model_outputs() {
    const auto folder = std::filesystem::temp_directory_path() / "logreg-req1_4-artifacts";
    std::filesystem::create_directories(folder);
    auto config = small_config();
    config.best_model_json = (folder / "best.json").string();
    config.last_model_json = (folder / "last.json").string();
    config.history_csv = (folder / "history.csv").string();
    config.measurements_csv = (folder / "measurements.csv").string();
    const auto train = make_dataset({-1, 1}, {0, 1});
    const auto validation = make_dataset({-1, 1}, {0, 1});
    const auto result = logreg::run_training(train, validation, config, reference_gradient());
    logreg::write_run_artifacts(config, result);

    std::ifstream history(config.history_csv);
    std::string header;
    std::getline(history, header);
    require(header == "epoch,train_loss,validation_loss,validation_accuracy,best_validation_accuracy,quality_reached",
            "history CSV schema");
    std::size_t lines = 1;
    std::string line;
    while (std::getline(history, line)) {
        ++lines;
    }
    require(lines == result.history.size() + 1, "one history CSV row per epoch");

    std::ifstream measurements(config.measurements_csv);
    std::getline(measurements, header);
    require(header == "backend,seed,n_samples,n_features,batch_size,learning_rate,epoch,core_seconds,full_epoch_seconds,cumulative_full_seconds,time_to_quality_seconds,early_stopping_enabled,patience",
            "measurement CSV schema");
    std::getline(measurements, line);
    require(line.find("sequential,44,5,1,3,") == 0,
            "measurement CSV row includes backend and run parameters");
    std::stringstream row(line);
    std::vector<std::string> columns;
    std::string column;
    while (std::getline(row, column, ',')) {
        columns.push_back(column);
    }
    require(columns.size() == 13 && !columns[7].empty() && !columns[8].empty() &&
                !columns[9].empty() && !columns[10].empty() && columns[11] == "false" &&
                columns[12] == "5",
            "measurement CSV distinguishes core/full time and includes run settings");
    require(std::filesystem::exists(config.best_model_json), "best model JSON written");
    require(std::filesystem::exists(config.last_model_json), "last model JSON written");
    const auto best_model = logreg::read_model_json(config.best_model_json);
    require(best_model.weights.size() == train.n_features, "artifact model dimension");
    history.close();
    measurements.close();
    std::filesystem::remove_all(folder);
}

} // namespace

int main() {
    try {
        training_shuffles_deterministically_and_keeps_incomplete_batch();
        early_stopping_patience_and_disabled_mode_are_correct();
        best_checkpoint_is_distinct_from_last_model_when_validation_falls();
        config_and_model_json_round_trip_and_cli_config_is_exclusive();
        artifacts_have_expected_csv_schema_and_model_outputs();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS: req1.4 training, config, and artifacts contract\n";
    return 0;
}
