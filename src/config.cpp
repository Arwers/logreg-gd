#include "logreg/config.hpp"
#include "logreg/csv.hpp"

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace logreg {
namespace {

void ensure_parent_directory(const std::string& path) {
    const auto parent = std::filesystem::u8path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

Json::Value parse_json_file(const std::string& path) {
    std::ifstream input(std::filesystem::u8path(path));
    if (!input) {
        throw std::runtime_error("cannot open JSON file: " + path);
    }
    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    Json::Value root;
    std::string errors;
    if (!Json::parseFromStream(builder, input, &root, &errors)) {
        throw std::invalid_argument("invalid JSON in " + path + ": " + errors);
    }
    return root;
}

void write_json_file(const std::string& path, const Json::Value& root) {
    ensure_parent_directory(path);
    std::ofstream output(std::filesystem::u8path(path));
    if (!output) {
        throw std::runtime_error("cannot write JSON file: " + path);
    }
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "  ";
    std::unique_ptr<Json::StreamWriter> writer(builder.newStreamWriter());
    if (writer->write(root, &output) != 0 || !output.good()) {
        throw std::runtime_error("failed while writing JSON file: " + path);
    }
    output << '\n';
}

void require_object(const Json::Value& value, const std::string& name) {
    if (!value.isObject()) {
        throw std::invalid_argument(name + " must be a JSON object");
    }
}

void require_exact_keys(const Json::Value& value,
                        const std::set<std::string>& expected,
                        const std::string& name) {
    require_object(value, name);
    std::set<std::string> actual;
    for (const auto& key : value.getMemberNames()) {
        actual.insert(key);
    }
    if (actual != expected) {
        throw std::invalid_argument(name + " has missing or unknown fields");
    }
}

std::uint64_t read_u64(const Json::Value& value, const std::string& name) {
    if (!value.isUInt64()) {
        throw std::invalid_argument(name + " must be a non-negative integer");
    }
    return value.asUInt64();
}

std::size_t read_size(const Json::Value& value, const std::string& name) {
    const auto number = read_u64(value, name);
    if (number > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(name + " is too large for this platform");
    }
    return static_cast<std::size_t>(number);
}

double read_number(const Json::Value& value, const std::string& name) {
    if (!value.isNumeric() || !std::isfinite(value.asDouble())) {
        throw std::invalid_argument(name + " must be a finite JSON number");
    }
    return value.asDouble();
}

std::string read_string(const Json::Value& value, const std::string& name) {
    if (!value.isString()) {
        throw std::invalid_argument(name + " must be a string");
    }
    return value.asString();
}

Backend parse_backend(const std::string& value) {
    for (const auto backend : {Backend::Sequential, Backend::OpenMP, Backend::Mpi, Backend::Cuda}) {
        if (value == backend_name(backend)) {
            return backend;
        }
    }
    throw std::invalid_argument("backend must be sequential, openmp, mpi, or cuda");
}

RunConfig config_from_json(const Json::Value& root) {
    require_object(root, "config");
    std::set<std::string> keys{"seed", "n_samples", "n_features", "learning_rate", "batch_size",
                               "epochs", "validation_accuracy_threshold", "early_stopping",
                               "backend", "num_threads", "artifacts"};
    for (const auto* key : {"data_csv", "cuda_block_size", "experiment"}) {
        if (root.isMember(key)) {
            keys.insert(key);
        }
    }
    require_exact_keys(root, keys, "config");
    const auto& early = root["early_stopping"];
    require_exact_keys(early, {"enabled", "patience"}, "early_stopping");
    const auto& artifacts = root["artifacts"];
    require_exact_keys(artifacts,
                       {"best_model_json", "last_model_json", "history_csv", "measurements_csv"},
                       "artifacts");

    RunConfig config;
    if (root.isMember("data_csv")) {
        config.data_csv = read_string(root["data_csv"], "data_csv");
    }
    if (root.isMember("cuda_block_size")) {
        const auto size = read_size(root["cuda_block_size"], "cuda_block_size");
        if (size > 1024) {
            throw std::invalid_argument("cuda_block_size must be at most 1024");
        }
        config.cuda_block_size = static_cast<int>(size);
    }
    if (root.isMember("experiment")) {
        const auto& experiment = root["experiment"];
        require_exact_keys(experiment, {"batch_sizes", "output_dir", "repeats", "warmups"},
                           "experiment");
        if (!experiment["batch_sizes"].isArray()) {
            throw std::invalid_argument("experiment.batch_sizes must be an array");
        }
        for (const auto& size : experiment["batch_sizes"]) {
            config.experiment.batch_sizes.push_back(read_size(size, "experiment.batch_sizes[]"));
        }
        config.experiment.output_dir = read_string(experiment["output_dir"], "experiment.output_dir");
        config.experiment.repeats = read_size(experiment["repeats"], "experiment.repeats");
        config.experiment.warmups = read_size(experiment["warmups"], "experiment.warmups");
    }
    config.seed = read_u64(root["seed"], "seed");
    config.n_samples = read_size(root["n_samples"], "n_samples");
    config.n_features = read_size(root["n_features"], "n_features");
    config.learning_rate = read_number(root["learning_rate"], "learning_rate");
    config.batch_size = read_size(root["batch_size"], "batch_size");
    config.epochs = read_size(root["epochs"], "epochs");
    config.validation_accuracy_threshold =
        read_number(root["validation_accuracy_threshold"], "validation_accuracy_threshold");
    if (!early["enabled"].isBool()) {
        throw std::invalid_argument("early_stopping.enabled must be a boolean");
    }
    config.early_stopping_enabled = early["enabled"].asBool();
    config.patience = read_size(early["patience"], "early_stopping.patience");

    config.backend = parse_backend(read_string(root["backend"], "backend"));
    const auto threads = read_size(root["num_threads"], "num_threads");
    if (threads > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("num_threads is too large");
    }
    config.num_threads = static_cast<int>(threads);
    config.best_model_json = read_string(artifacts["best_model_json"], "artifacts.best_model_json");
    config.last_model_json = read_string(artifacts["last_model_json"], "artifacts.last_model_json");
    config.history_csv = read_string(artifacts["history_csv"], "artifacts.history_csv");
    config.measurements_csv = read_string(artifacts["measurements_csv"], "artifacts.measurements_csv");
    validate_config(config);
    return config;
}

Json::Value config_to_json(const RunConfig& config) {
    validate_config(config);
    Json::Value root(Json::objectValue);
    root["data_csv"] = config.data_csv;
    root["cuda_block_size"] = config.cuda_block_size;
    auto& experiment = root["experiment"];
    experiment["batch_sizes"] = Json::Value(Json::arrayValue);
    for (const auto size : config.experiment.batch_sizes) {
        experiment["batch_sizes"].append(Json::UInt64(size));
    }
    experiment["output_dir"] = config.experiment.output_dir;
    experiment["repeats"] = Json::UInt64(config.experiment.repeats);
    experiment["warmups"] = Json::UInt64(config.experiment.warmups);
    root["seed"] = Json::UInt64(config.seed);
    root["n_samples"] = Json::UInt64(config.n_samples);
    root["n_features"] = Json::UInt64(config.n_features);
    root["learning_rate"] = config.learning_rate;
    root["batch_size"] = Json::UInt64(config.batch_size);
    root["epochs"] = Json::UInt64(config.epochs);
    root["validation_accuracy_threshold"] = config.validation_accuracy_threshold;
    root["backend"] = backend_name(config.backend);
    root["num_threads"] = config.num_threads;
    root["early_stopping"]["enabled"] = config.early_stopping_enabled;
    root["early_stopping"]["patience"] = Json::UInt64(config.patience);
    root["artifacts"]["best_model_json"] = config.best_model_json;
    root["artifacts"]["last_model_json"] = config.last_model_json;
    root["artifacts"]["history_csv"] = config.history_csv;
    root["artifacts"]["measurements_csv"] = config.measurements_csv;
    return root;
}

std::string require_value(const std::vector<std::string>& args, std::size_t& index) {
    if (index + 1 >= args.size()) {
        throw std::invalid_argument("missing value for " + args[index]);
    }
    return args[++index];
}

std::uint64_t parse_u64(const std::string& value, const std::string& flag) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(flag + " must be a non-negative integer");
    }
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument(flag + " must be an integer");
    }
    return static_cast<std::uint64_t>(parsed);
}

std::size_t parse_size(const std::string& value, const std::string& flag) {
    const auto parsed = parse_u64(value, flag);
    if (parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(flag + " is too large for this platform");
    }
    return static_cast<std::size_t>(parsed);
}

std::vector<std::size_t> parse_batch_sizes(const std::string& value) {
    std::vector<std::size_t> sizes;
    for (std::size_t start = 0;;) {
        const auto comma = value.find(',', start);
        const auto item = value.substr(start, comma - start);
        if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("--batch-sizes requires comma-separated positive integers");
        }
        sizes.push_back(parse_size(item, "--batch-sizes"));
        if (comma == std::string::npos) {
            return sizes;
        }
        start = comma + 1;
    }
}

double parse_double(const std::string& value, const std::string& flag) {
    std::size_t consumed = 0;
    const double parsed = std::stod(value, &consumed);
    if (consumed != value.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument(flag + " must be a finite number");
    }
    return parsed;
}

} // namespace

RunConfig read_config_json(const std::string& path) {
    return config_from_json(parse_json_file(path));
}

PreparedSplits load_run_splits(RunConfig& config) {
    const auto data = config.data_csv.empty()
        ? generate_dataset(config.n_samples, config.n_features, config.seed)
        : load_csv_dataset(config.data_csv);
    auto splits = prepare_splits(data, config.seed);
    config.n_samples = data.n_samples;
    config.n_features = data.n_features;
    return splits;
}

void write_config_json(const std::string& path, const RunConfig& config) {
    write_json_file(path, config_to_json(config));
}

void write_model_json(const std::string& path, const Model& model) {
    if (!std::isfinite(model.bias)) {
        throw std::invalid_argument("model bias must be finite");
    }
    Json::Value root(Json::objectValue);
    root["format_version"] = 1;
    root["bias"] = model.bias;
    root["weights"] = Json::Value(Json::arrayValue);
    for (const double weight : model.weights) {
        if (!std::isfinite(weight)) {
            throw std::invalid_argument("model weights must be finite");
        }
        root["weights"].append(weight);
    }
    write_json_file(path, root);
}

Model read_model_json(const std::string& path) {
    const auto root = parse_json_file(path);
    require_exact_keys(root, {"format_version", "bias", "weights"}, "model");
    if (!root["format_version"].isInt() || root["format_version"].asInt() != 1) {
        throw std::invalid_argument("unsupported model JSON format_version");
    }
    if (!root["weights"].isArray()) {
        throw std::invalid_argument("model weights must be a JSON array");
    }
    Model model;
    model.bias = read_number(root["bias"], "bias");
    model.weights.reserve(root["weights"].size());
    for (Json::ArrayIndex index = 0; index < root["weights"].size(); ++index) {
        model.weights.push_back(read_number(root["weights"][index], "weights[]"));
    }
    return model;
}

void write_run_artifacts(const RunConfig& config, const TrainingResult& result) {
    validate_config(config);
    write_model_json(config.best_model_json, result.best_model);
    write_model_json(config.last_model_json, result.last_model);

    ensure_parent_directory(config.history_csv);
    std::ofstream history(std::filesystem::u8path(config.history_csv));
    if (!history) {
        throw std::runtime_error("cannot write history CSV: " + config.history_csv);
    }
    history << "epoch,train_loss,validation_loss,validation_accuracy,best_validation_accuracy,quality_reached\n";
    history.precision(17);
    double best_accuracy = -1.0;
    for (const auto& epoch : result.history) {
        best_accuracy = std::max(best_accuracy, epoch.validation_accuracy);
        history << epoch.epoch << ',' << epoch.train_loss << ',' << epoch.validation_loss << ','
                << epoch.validation_accuracy << ',' << best_accuracy << ','
                << (epoch.quality_reached ? "true" : "false") << '\n';
    }
    if (!history.good()) {
        throw std::runtime_error("failed while writing history CSV: " + config.history_csv);
    }

    ensure_parent_directory(config.measurements_csv);
    std::ofstream measurements(std::filesystem::u8path(config.measurements_csv));
    if (!measurements) {
        throw std::runtime_error("cannot write measurements CSV: " + config.measurements_csv);
    }
    measurements << "backend,seed,n_samples,n_features,batch_size,learning_rate,epoch,core_seconds,"
                    "full_epoch_seconds,cumulative_full_seconds,time_to_quality_seconds,"
                    "early_stopping_enabled,patience\n";
    measurements.precision(17);
    bool wrote_time_to_quality = false;
    for (const auto& epoch : result.history) {
        measurements << (result.execution_scope.empty() ? backend_name(config.backend)
                                                        : result.execution_scope)
                     << ',' << config.seed << ',' << config.n_samples
                     << ',' << config.n_features << ',' << config.batch_size << ','
                     << config.learning_rate << ',' << epoch.epoch << ',' << epoch.core_seconds << ','
                     << epoch.full_epoch_seconds << ',' << epoch.cumulative_full_seconds << ',';
        if (!wrote_time_to_quality && epoch.quality_reached &&
            result.time_to_quality_seconds.has_value()) {
            measurements << *result.time_to_quality_seconds;
            wrote_time_to_quality = true;
        }
        measurements << ',' << (config.early_stopping_enabled ? "true" : "false") << ','
                     << config.patience << '\n';
    }
    if (!measurements.good()) {
        throw std::runtime_error("failed while writing measurements CSV: " + config.measurements_csv);
    }
}

CliOptions parse_cli(const std::vector<std::string>& args) {
    CliOptions options;
    if (args.size() == 1 && args[0] == "--help") {
        options.show_help = true;
        return options;
    }
    for (const auto& argument : args) {
        if (argument == "--config") {
            if (args.size() != 2 || args[0] != "--config") {
                throw std::invalid_argument("--config cannot be combined with CLI overrides");
            }
            options.config = read_config_json(args[1]);
            options.config_path = args[1];
            return options;
        }
    }

    bool experiment_requested = false;
    for (std::size_t index = 0; index < args.size(); ++index) {
        const std::string& flag = args[index];
        if (flag == "--save-config") {
            if (options.save_config_only) {
                throw std::invalid_argument("--save-config may be specified once");
            }
            options.save_config_only = true;
            options.config_path = require_value(args, index);
        } else if (flag == "--seed") {
            options.config.seed = parse_u64(require_value(args, index), flag);
        } else if (flag == "--n-samples") {
            options.config.n_samples = parse_size(require_value(args, index), flag);
        } else if (flag == "--n-features") {
            options.config.n_features = parse_size(require_value(args, index), flag);
        } else if (flag == "--data-csv") {
            options.config.data_csv = require_value(args, index);
            if (options.config.data_csv.empty()) {
                throw std::invalid_argument("--data-csv requires a non-empty path");
            }
        } else if (flag == "--learning-rate") {
            options.config.learning_rate = parse_double(require_value(args, index), flag);
        } else if (flag == "--batch-size") {
            options.config.batch_size = parse_size(require_value(args, index), flag);
        } else if (flag == "--batch-sizes") {
            if (!options.config.experiment.batch_sizes.empty()) {
                throw std::invalid_argument("--batch-sizes may be specified once");
            }
            options.config.experiment.batch_sizes = parse_batch_sizes(require_value(args, index));
        } else if (flag == "--experiment-dir") {
            experiment_requested = true;
            options.config.experiment.output_dir = require_value(args, index);
        } else if (flag == "--repeats") {
            experiment_requested = true;
            options.config.experiment.repeats = parse_size(require_value(args, index), flag);
        } else if (flag == "--warmups") {
            experiment_requested = true;
            options.config.experiment.warmups = parse_size(require_value(args, index), flag);
        } else if (flag == "--epochs") {
            options.config.epochs = parse_size(require_value(args, index), flag);
        } else if (flag == "--validation-accuracy-threshold") {
            options.config.validation_accuracy_threshold = parse_double(require_value(args, index), flag);
        } else if (flag == "--backend") {
            options.config.backend = parse_backend(require_value(args, index));
        } else if (flag == "--cuda-block-size") {
            const auto size = parse_size(require_value(args, index), flag);
            if (size > 1024) {
                throw std::invalid_argument("--cuda-block-size must be at most 1024");
            }
            options.config.cuda_block_size = static_cast<int>(size);
        } else if (flag == "--threads") {
            const auto value = parse_size(require_value(args, index), flag);
            if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("--threads is too large");
            }
            options.config.num_threads = static_cast<int>(value);
        } else if (flag == "--early-stopping") {
            options.config.early_stopping_enabled = true;
        } else if (flag == "--no-early-stopping") {
            options.config.early_stopping_enabled = false;
        } else if (flag == "--patience") {
            options.config.patience = parse_size(require_value(args, index), flag);
        } else if (flag == "--best-model") {
            options.config.best_model_json = require_value(args, index);
        } else if (flag == "--last-model") {
            options.config.last_model_json = require_value(args, index);
        } else if (flag == "--history-csv") {
            options.config.history_csv = require_value(args, index);
        } else if (flag == "--measurements-csv") {
            options.config.measurements_csv = require_value(args, index);
        } else {
            throw std::invalid_argument("unknown CLI option: " + flag);
        }
    }
    if (experiment_requested && options.config.experiment.batch_sizes.empty()) {
        throw std::invalid_argument("experiment options require --batch-sizes");
    }
    validate_config(options.config);
    return options;
}

std::string cli_help() {
    return "Usage: logreg_train [options]\n"
           "       logreg_train --config FILE\n"
           "       logreg_train --save-config FILE [options]\n\n"
           "Options:\n"
           "  --seed N --n-samples N --n-features N\n"
           "  --data-csv FILE\n"
           "  --learning-rate X --batch-size N --epochs N\n"
           "  --batch-sizes N,N --experiment-dir DIR --repeats N --warmups N\n"
           "  --backend sequential|openmp|mpi|cuda --threads N --cuda-block-size N\n"
           "  --validation-accuracy-threshold X\n"
           "  --early-stopping|--no-early-stopping --patience N\n"
           "  --best-model FILE --last-model FILE\n"
           "  --history-csv FILE --measurements-csv FILE --help\n";
}

} // namespace logreg
