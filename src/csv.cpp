#include "logreg/csv.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace logreg {
namespace {

[[noreturn]] void malformed(const std::string& path, std::size_t row, std::size_t column,
                            const std::string& message) {
    throw std::invalid_argument(path + ": row " + std::to_string(row) + ", column " +
                                std::to_string(column) + ": " + message);
}

std::vector<std::string_view> fields(std::string_view line) {
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }
    std::vector<std::string_view> result;
    for (std::size_t start = 0;;) {
        const auto comma = line.find(',', start);
        const auto field = line.substr(start, comma - start);
        const auto first = field.find_first_not_of(" \t");
        result.push_back(first == field.npos
            ? std::string_view{}
            : field.substr(first, field.find_last_not_of(" \t") - first + 1));
        if (comma == line.npos) {
            return result;
        }
        start = comma + 1;
    }
}

} // namespace

Dataset load_csv_dataset(const std::string& path) {
    std::ifstream input(std::filesystem::u8path(path), std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open dataset CSV: " + path);
    }
    std::string line;
    if (!std::getline(input, line)) {
        malformed(path, 1, 1, "expected a header");
    }
    const auto header = fields(line);
    if (header.size() < 2) {
        malformed(path, 1, 2, "expected at least one feature and a label column");
    }
    Dataset dataset;
    dataset.n_features = header.size() - 1;
    for (std::size_t index = 0; index < dataset.n_features; ++index) {
        const auto expected = "x" + std::to_string(index + 1);
        if (header[index] != expected) {
            malformed(path, 1, index + 1, "expected feature header " + expected);
        }
    }
    if (header.back() != "label") {
        malformed(path, 1, header.size(), "expected label header");
    }

    std::istringstream number;
    number.imbue(std::locale::classic());
    number >> std::noskipws;
    const auto columns = header.size();
    for (std::size_t row = 2; std::getline(input, line); ++row) {
        const auto values = fields(line);
        if (values.size() < columns) {
            malformed(path, row, values.size() + 1, "missing field");
        }
        if (values.size() > columns) {
            malformed(path, row, columns + 1, "unexpected extra field");
        }
        for (std::size_t index = 0; index < dataset.n_features; ++index) {
            double value = 0.0;
            number.clear();
            number.str(std::string(values[index]));
            if (!(number >> value) || !number.eof() || !std::isfinite(value)) {
                malformed(path, row, index + 1, "expected a finite decimal feature");
            }
            dataset.features.push_back(value);
        }
        if (values.back() != "0" && values.back() != "1") {
            malformed(path, row, columns, "expected binary label 0 or 1");
        }
        dataset.labels.push_back(values.back() == "1" ? 1 : 0);
    }
    if (input.bad() || !input.eof()) {
        throw std::runtime_error("failed while reading dataset CSV: " + path);
    }
    dataset.n_samples = dataset.labels.size();
    if (dataset.n_samples == 0) {
        malformed(path, 2, 1, "expected at least one data row");
    }
    return dataset;
}

} // namespace logreg
