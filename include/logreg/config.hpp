#pragma once

#include "logreg/training.hpp"

#include <string>
#include <vector>

namespace logreg {

struct CliOptions {
    RunConfig config;
    bool show_help = false;
    bool save_config_only = false;
    std::string config_path;
};

RunConfig read_config_json(const std::string& path);
PreparedSplits load_run_splits(RunConfig& config);
void write_config_json(const std::string& path, const RunConfig& config);
void write_model_json(const std::string& path, const Model& model);
Model read_model_json(const std::string& path);
void write_run_artifacts(const RunConfig& config, const TrainingResult& result);

// args excludes argv[0]. A --config invocation may contain only --config and
// its path; direct CLI options may optionally be combined with --save-config.
CliOptions parse_cli(const std::vector<std::string>& args);
std::string cli_help();

} // namespace logreg
