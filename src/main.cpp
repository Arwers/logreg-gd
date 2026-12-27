#include "logreg/config.hpp"
#include "logreg/openmp.hpp"

#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    std::vector<std::string> arguments;
    for (int index = 1; index < argc; ++index) {
        arguments.emplace_back(argv[index]);
    }

    try {
        const auto options = logreg::parse_cli(arguments);
        if (options.show_help) {
            std::cout << logreg::cli_help();
            return 0;
        }
        if (options.save_config_only) {
            logreg::write_config_json(options.config_path, options.config);
            std::cout << "Wrote configuration to " << options.config_path << '\n';
            return 0;
        }

        const auto dataset = logreg::generate_dataset(
            options.config.n_samples, options.config.n_features, options.config.seed);
        const auto splits = logreg::prepare_splits(dataset, options.config.seed);

        logreg::GradientComputer gradient_computer;
        if (options.config.backend == logreg::Backend::Sequential) {
            gradient_computer = [](const auto& data, const auto& indices, const auto& model) {
                return logreg::compute_batch_gradient(data, indices, model);
            };
        } else {
            const int threads = options.config.num_threads;
            gradient_computer = [threads](const auto& data, const auto& indices, const auto& model) {
                return logreg::compute_batch_gradient_openmp(data, indices, model, threads);
            };
        }

        const auto result = logreg::run_training(
            splits.train, splits.validation, options.config, gradient_computer);
        logreg::write_run_artifacts(options.config, result);

        std::cout << "Backend: " << logreg::backend_name(options.config.backend) << '\n'
                  << "Epochs completed: " << result.history.size() << '\n'
                  << "Best validation accuracy: "
                  << result.history[result.best_epoch - 1].validation_accuracy << '\n';
        if (result.time_to_quality_seconds.has_value()) {
            std::cout << "Time to validation accuracy threshold: "
                      << *result.time_to_quality_seconds << " s\n";
        } else {
            std::cout << "Validation accuracy threshold was not reached\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
