#include "logreg/experiment.hpp"
#include "logreg/config.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <locale>
#include <stdexcept>
#include <utility>

namespace logreg {
namespace {

using Clock = std::chrono::steady_clock;

struct RunStatistics {
    const ExperimentRun* run;
    double epoch_core;
    double epoch_full;
};

double quantile(const std::vector<double>& sorted, double fraction) {
    const double position = fraction * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (position - static_cast<double>(lower)) * (sorted[upper] - sorted[lower]);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return quantile(values, 0.5);
}

double write_distribution(std::ostream& output, std::vector<double> values) {
    if (values.empty()) {
        output << ",,";
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double mid = quantile(values, 0.5);
    output << ',' << mid << ',' << quantile(values, 0.75) - quantile(values, 0.25);
    return mid;
}

const EpochMetrics& best_epoch(const ExperimentRun& run) {
    return run.result.history.at(run.result.best_epoch - 1);
}

void write_optional(std::ostream& output, std::optional<double> value) {
    if (value) {
        output << *value;
    }
}

std::ofstream csv_output(const std::filesystem::path& path) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output.imbue(std::locale::classic());
    output.precision(17);
    return output;
}

void write_identity(std::ostream& output, const RunConfig& config, const ExperimentRun& run) {
    output << backend_name(config.backend) << ',' << run.result.execution_scope << ','
           << config.seed << ',' << config.n_samples << ',' << config.n_features << ','
           << config.num_threads << ',' << run.result.mpi_ranks << ',' << config.cuda_block_size
           << ',' << run.batch_size << ',' << run.repetition;
}

} // namespace

std::vector<ExperimentRun> run_batch_experiment(
    const RunConfig& config, const ExperimentRunner& run,
    const std::function<double(double)>& synchronize_time) {
    validate_config(config);
    if (config.experiment.batch_sizes.empty() || !run) {
        throw std::invalid_argument("batch experiment requires a non-empty list and a runner");
    }
    auto point = config;
    point.experiment.batch_sizes.clear();
    for (std::size_t warmup = 0; warmup < config.experiment.warmups; ++warmup) {
        for (const auto size : config.experiment.batch_sizes) {
            point.batch_size = size;
            (void)run(point);
        }
    }

    std::vector<ExperimentRun> measured;
    for (std::size_t index = 0; index < config.experiment.repeats; ++index) {
        for (const auto size : config.experiment.batch_sizes) {
            point.batch_size = size;
            const auto start = Clock::now();
            auto result = run(point);
            const double wall = std::chrono::duration<double>(Clock::now() - start).count();
            measured.push_back({size, index + 1, synchronize_time ? synchronize_time(wall) : wall,
                                std::move(result)});
        }
    }
    return measured;
}

void check_experiment_directory(const std::string& path) {
    const auto directory = std::filesystem::u8path(path);
    if (std::filesystem::exists(directory) &&
        (!std::filesystem::is_directory(directory) || !std::filesystem::is_empty(directory))) {
        throw std::invalid_argument("experiment output must be a new or empty directory: " + path);
    }
}

void write_experiment_artifacts(const RunConfig& config, const PreparedSplits& splits,
                                const std::vector<ExperimentRun>& runs, double input_seconds) {
    if (runs.empty()) {
        throw std::invalid_argument("experiment has no measured runs");
    }
    check_experiment_directory(config.experiment.output_dir);
    const auto directory = std::filesystem::u8path(config.experiment.output_dir);
    std::filesystem::create_directories(directory);
    write_config_json((directory / "config.json").u8string(), config);

    const char* identity = "backend,scope,seed,n_samples,n_features,threads,mpi_ranks,"
                           "cuda_block_size,batch_size,repetition";
    auto epochs = csv_output(directory / "epochs.csv");
    epochs << identity << ",epoch,train_loss,validation_loss,validation_accuracy,core_seconds,"
             "full_epoch_seconds,cumulative_full_seconds,quality_reached,time_to_quality_seconds\n";
    auto raw = csv_output(directory / "runs.csv");
    raw << identity << ",epochs,best_epoch,best_train_loss,best_validation_loss,"
           "best_validation_accuracy,median_core_seconds,median_full_epoch_seconds,"
           "run_seconds,input_seconds,train_rows,time_to_quality_seconds\n";
    std::vector<RunStatistics> statistics;
    for (const auto& run : runs) {
        const auto& best = best_epoch(run);
        std::vector<double> core;
        std::vector<double> full;
        bool first_hit = true;
        for (const auto& epoch : run.result.history) {
            core.push_back(epoch.core_seconds);
            full.push_back(epoch.full_epoch_seconds);
            write_identity(epochs, config, run);
            epochs << ',' << epoch.epoch << ',' << epoch.train_loss << ',' << epoch.validation_loss
                   << ',' << epoch.validation_accuracy << ',' << epoch.core_seconds << ','
                   << epoch.full_epoch_seconds << ',' << epoch.cumulative_full_seconds
                   << ',' << (epoch.quality_reached ? 1 : 0) << ',';
            if (first_hit && epoch.quality_reached) {
                write_optional(epochs, run.result.time_to_quality_seconds);
                first_hit = false;
            }
            epochs << '\n';
        }
        const RunStatistics run_stats{&run, median(std::move(core)), median(std::move(full))};
        statistics.push_back(run_stats);
        write_identity(raw, config, run);
        raw << ',' << run.result.history.size() << ',' << best.epoch << ',' << best.train_loss
            << ',' << best.validation_loss << ',' << best.validation_accuracy
            << ',' << run_stats.epoch_core << ',' << run_stats.epoch_full << ',' << run.wall_seconds
            << ',' << input_seconds << ',' << splits.train.n_samples << ',';
        write_optional(raw, run.result.time_to_quality_seconds);
        raw << '\n';
    }
    epochs.close();
    raw.close();

    auto summary = csv_output(directory / "summary.csv");
    summary << "batch_size,repeats,quality_hits,median_train_loss,iqr_train_loss,"
               "median_validation_loss,iqr_validation_loss,median_validation_accuracy,"
               "iqr_validation_accuracy,median_core_seconds,iqr_core_seconds,"
               "median_full_epoch_seconds,iqr_full_epoch_seconds,median_run_seconds,"
               "iqr_run_seconds,median_time_to_quality_seconds,iqr_time_to_quality_seconds\n";
    double winning_accuracy = -1.0;
    const ExperimentRun* winning_run = nullptr;
    for (const auto size : config.experiment.batch_sizes) {
        std::vector<double> losses, validation_losses, accuracies, core, full, wall, quality;
        const ExperimentRun* first_run = nullptr;
        for (const auto& stats : statistics) {
            const auto& run = *stats.run;
            if (run.batch_size != size) {
                continue;
            }
            if (first_run == nullptr) {
                first_run = &run;
            }
            const auto& best = best_epoch(run);
            losses.push_back(best.train_loss);
            validation_losses.push_back(best.validation_loss);
            accuracies.push_back(best.validation_accuracy);
            core.push_back(stats.epoch_core);
            full.push_back(stats.epoch_full);
            wall.push_back(run.wall_seconds);
            if (run.result.time_to_quality_seconds) {
                quality.push_back(*run.result.time_to_quality_seconds);
            }
        }
        summary << size << ',' << accuracies.size() << ',' << quality.size();
        write_distribution(summary, std::move(losses));
        write_distribution(summary, std::move(validation_losses));
        const double accuracy = write_distribution(summary, std::move(accuracies));
        write_distribution(summary, std::move(core));
        write_distribution(summary, std::move(full));
        write_distribution(summary, std::move(wall));
        write_distribution(summary, std::move(quality));
        summary << '\n';
        if (first_run != nullptr && accuracy > winning_accuracy) {
            winning_accuracy = accuracy;
            winning_run = first_run;
        }
    }
    summary.close();

    if (winning_run == nullptr || splits.test.n_samples == 0) {
        throw std::invalid_argument("test evaluation requires a selected model and test data");
    }
    const auto totals = evaluate_totals(splits.test, winning_run->result.best_model);
    const auto count = static_cast<double>(splits.test.n_samples);
    auto test = csv_output(directory / "test_metrics.csv");
    test << identity << ",best_epoch,test_rows,test_loss,test_accuracy\n";
    write_identity(test, config, *winning_run);
    test << ',' << winning_run->result.best_epoch << ',' << splits.test.n_samples << ','
         << totals.loss / count << ',' << static_cast<double>(totals.correct) / count << '\n';
    test.close();
}

} // namespace logreg
