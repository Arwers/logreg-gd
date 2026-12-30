#pragma once

#include "logreg/data.hpp"

#include <string>

namespace logreg {

// Reads x1,x2,...,xN,label into an owned, row-major dataset.
Dataset load_csv_dataset(const std::string& path);

} // namespace logreg
