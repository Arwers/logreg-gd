#include "logreg/config.hpp"
#include "logreg/experiment.hpp"
#include "logreg/openmp.hpp"

#ifdef LOGREG_ENABLE_CUDA
#include "logreg/cuda.hpp"
#endif

#ifdef LOGREG_ENABLE_MPI
#include "logreg/mpi.hpp"
#endif

#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void write_output(const logreg::RunConfig& config, const logreg::TrainingResult& result) {
    logreg::write_run_artifacts(config, result);
    std::cout << "Backend: " << (result.execution_scope.empty()
        ? logreg::backend_name(config.backend) : result.execution_scope) << '\n';
    if (result.mpi_ranks > 0) {
        std::cout << "MPI ranks: " << result.mpi_ranks << '\n';
    }
    std::cout << "Epochs completed: " << result.history.size() << '\n'
              << "Best validation accuracy: "
              << result.history[result.best_epoch - 1].validation_accuracy << '\n';
    if (result.time_to_quality_seconds.has_value()) {
        std::cout << "Time to validation accuracy threshold: "
                  << *result.time_to_quality_seconds << " s\n";
    } else {
        std::cout << "Validation accuracy threshold was not reached\n";
    }
}

logreg::TrainingResult train_on_single_process(const logreg::PreparedSplits& splits,
                                               const logreg::RunConfig& config) {
    if (config.backend == logreg::Backend::Cuda) {
#ifdef LOGREG_ENABLE_CUDA
        return logreg::run_training_cuda(splits.train, splits.validation, config);
#else
        throw std::runtime_error("CUDA backend unavailable; rebuild with -DLOGREG_ENABLE_CUDA=ON");
#endif
    }
    return logreg::run_training(splits.train, splits.validation, config,
        [&](const auto& data, const auto& indices, const auto& model) {
            if (config.backend == logreg::Backend::Sequential) {
                return logreg::compute_batch_gradient(data, indices, model);
            }
            return logreg::compute_batch_gradient_openmp(data, indices, model, config.num_threads);
        });
}

using RootAction = std::function<void(const std::function<void()>&)>;
using Trainer = std::function<logreg::TrainingResult(const logreg::PreparedSplits&,
                                                     const logreg::RunConfig&)>;

void run_workload(logreg::RunConfig config, const RootAction& on_root, const Trainer& train,
                  const std::function<double(double)>& synchronize_time = {}) {
    logreg::PreparedSplits splits;
    const bool experiment = !config.experiment.batch_sizes.empty();
    double input_seconds = 0.0;
    on_root([&] {
        if (experiment) {
            logreg::check_experiment_directory(config.experiment.output_dir);
        }
        const auto start = std::chrono::steady_clock::now();
        splits = logreg::load_run_splits(config);
        input_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    });
    if (!experiment) {
        const auto result = train(splits, config);
        on_root([&] { write_output(config, result); });
        return;
    }
    const auto runs = logreg::run_batch_experiment(config, [&](const auto& point) {
        return train(splits, point);
    }, synchronize_time);
    on_root([&] {
        logreg::write_experiment_artifacts(config, splits, runs, input_seconds);
        std::cout << "Wrote " << runs.size() << " measured runs to " << config.experiment.output_dir
                  << '\n';
    });
}

int run_mpi(logreg::RunConfig config) {
#ifdef LOGREG_ENABLE_MPI
    const logreg::MpiSession mpi;
    try {
        const bool root = mpi.rank() == 0;
        run_workload(std::move(config), [&](const auto& action) { mpi.root_action(action); },
            [&](const auto& splits, const auto& point) {
                return logreg::run_training_mpi(root ? &splits.train : nullptr,
                    root ? &splits.validation : nullptr, point, mpi);
            }, [&](double seconds) { return mpi.max_time(seconds); });
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error (MPI rank " << mpi.rank() << "): " << error.what() << '\n';
        mpi.abort(2);
        return 2;
    }
#else
    (void)config;
    throw std::runtime_error("MPI backend unavailable; rebuild with -DLOGREG_ENABLE_MPI=ON");
#endif
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t* argv[]) {
#else
int main(int argc, char* argv[]) {
#endif
    try {
        std::vector<std::string> arguments;
        for (int index = 1; index < argc; ++index) {
#ifdef _WIN32
            arguments.push_back(std::filesystem::path(argv[index]).u8string());
#else
            arguments.emplace_back(argv[index]);
#endif
        }

        auto options = logreg::parse_cli(arguments);
        if (options.show_help) {
            std::cout << logreg::cli_help();
            return 0;
        }
        if (options.save_config_only) {
            logreg::write_config_json(options.config_path, options.config);
            std::cout << "Wrote configuration to " << options.config_path << '\n';
            return 0;
        }
        if (options.config.backend == logreg::Backend::Mpi) {
            return run_mpi(options.config);
        }

        run_workload(std::move(options.config), [](const auto& action) { action(); },
                     train_on_single_process);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
