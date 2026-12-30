#pragma once

#include "logreg/training.hpp"

#include <mpi.h>

namespace logreg {

class MpiSession {
public:
    MpiSession();
    ~MpiSession();
    MpiSession(const MpiSession&) = delete;
    MpiSession& operator=(const MpiSession&) = delete;

    int rank() const { return rank_; }
    int size() const { return size_; }
    bool local() const { return local_; }
    void root_action(const std::function<void()>& action) const;
    double max_time(double seconds) const;
    void abort(int code) const;

private:
    int rank_ = 0;
    int size_ = 0;
    bool local_ = true;
};

struct MpiShard {
    Dataset records;
    std::size_t first_row = 0;
    std::size_t total_rows = 0;
};

// Only rank zero supplies the full dataset. Collectives use MPI_COMM_WORLD.
MpiShard scatter_dataset(const Dataset* root_data, const MpiSession& mpi);
BatchGradient compute_batch_gradient_mpi(const MpiShard& train,
                                         const std::vector<std::size_t>& indices,
                                         const Model& model);
ValidationMetrics evaluate_mpi(const MpiShard& validation, const Model& model);
TrainingResult run_training_mpi(const Dataset* root_train, const Dataset* root_validation,
                                const RunConfig& config, const MpiSession& mpi);

} // namespace logreg
