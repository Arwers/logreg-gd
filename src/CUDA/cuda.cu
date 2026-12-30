#include "logreg/cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace logreg {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("CUDA buffer size overflow");
    }
    return left * right;
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), checked_product(size, sizeof(T))),
                   "cudaMalloc");
    }

    ~DeviceBuffer() { (void)cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() const { return data_; }
    void swap_with(DeviceBuffer& other) { std::swap(data_, other.data_); }

    void upload(const T* host, std::size_t count) const {
        check_cuda(cudaMemcpy(data_, host, count * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }

    void download(T* host, std::size_t count) const {
        check_cuda(cudaMemcpy(host, data_, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }

private:
    T* data_ = nullptr;
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const { return event_; }
    void record() const { check_cuda(cudaEventRecord(event_), "cudaEventRecord"); }

private:
    cudaEvent_t event_ = nullptr;
};

constexpr int tile_limit = 128;
constexpr int grid_limit = 65535;

int blocks_for(std::size_t count, int threads, int limit) {
    return static_cast<int>(std::min<std::size_t>(1 + (count - 1) / threads, limit));
}

__device__ double stable_sigmoid(double logit) {
    const double exponential = exp(-fabs(logit));
    return logit >= 0.0 ? 1.0 / (1.0 + exponential) : exponential / (1.0 + exponential);
}

__global__ void predict(const double* features, const std::uint8_t* labels, const double* model,
                        std::size_t rows, std::size_t width, double* errors, double* losses,
                        std::uint8_t* correct) {
    for (std::size_t sample = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         sample < rows; sample += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const double* row = features + sample * width;
        double logit = model[width];
        for (std::size_t column = 0; column < width; ++column) {
            logit += model[column] * row[column];
        }
        const auto label = labels[sample];
        const double probability = stable_sigmoid(logit);
        const double signed_logit = label == 1 ? -logit : logit;
        errors[sample] = probability - label;
        losses[sample] = fmax(signed_logit, 0.0) + log1p(exp(-fabs(signed_logit)));
        correct[sample] = (probability >= 0.5) == (label == 1) ? 1 : 0;
    }
}

__global__ void reduce_tiles(const double* features, const double* errors, const double* losses,
                             const std::uint8_t* correct, std::size_t rows, std::size_t width,
                             int tiles, bool validation, double* partials) {
    extern __shared__ double shared[];
    const std::size_t columns = validation ? 2 : width + 2;
    const auto stride = static_cast<std::size_t>(tiles) * blockDim.x;
    for (std::size_t job = blockIdx.x; job < columns * tiles; job += gridDim.x) {
        const std::size_t column = job / tiles;
        const std::size_t tile = job % tiles;
        double sum = 0.0;
        for (std::size_t row = tile * blockDim.x + threadIdx.x; row < rows; row += stride) {
            if (validation) {
                sum += column == 0 ? losses[row] : correct[row];
            } else if (column < width) {
                sum += errors[row] * features[row * width + column];
            } else {
                sum += column == width ? errors[row] : losses[row];
            }
        }
        shared[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned offset = blockDim.x / 2; offset > 0; offset /= 2) {
            if (threadIdx.x < offset) {
                shared[threadIdx.x] += shared[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            partials[job] = shared[0];
        }
        __syncthreads();
    }
}

__global__ void finish_reduction(const double* partials, double* values, const double* model,
                                 double* updated_model,
                                 std::size_t columns, int tiles, double scale,
                                 double learning_rate, int* invalid_update) {
    for (std::size_t column = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         column < columns; column += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        double value = 0.0;
        for (int tile = 0; tile < tiles; ++tile) {
            value += partials[column * tiles + tile];
        }
        values[column] = value * scale;
        if (model != nullptr && column + 1 < columns) {
            const double updated = model[column] - learning_rate * values[column];
            if (isfinite(updated)) {
                updated_model[column] = updated;
            } else {
                atomicExch(invalid_update, 1);
            }
        }
    }
}

int validate_capacity(const Model& model, std::size_t capacity, int threads) {
    if (model.weights.empty() || capacity == 0 || !valid_cuda_block_size(threads) ||
        !std::isfinite(model.bias) ||
        !std::all_of(model.weights.begin(), model.weights.end(), [](double value) {
            return std::isfinite(value);
        })) {
        throw std::invalid_argument("invalid CUDA model, capacity, or block size");
    }
    int device = 0;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (threads > properties.maxThreadsPerBlock) {
        throw std::invalid_argument("CUDA block exceeds the device thread limit");
    }
    return threads;
}

void validate_shape(const Dataset& data, std::size_t width) {
    if (data.n_samples == 0 || data.n_features != width ||
        data.features.size() != checked_product(data.n_samples, width) ||
        data.labels.size() != data.n_samples) {
        throw std::invalid_argument("invalid CUDA dataset dimensions");
    }
}

} // namespace

struct CudaTrainer::Impl {
    Impl(const Model& initial, std::size_t batch_capacity, int block)
        : width(initial.weights.size()), capacity(batch_capacity),
          threads(validate_capacity(initial, capacity, block)),
          host_features(checked_product(capacity, width)), host_labels(capacity),
          features(host_features.size()), labels(capacity), model(width + 1), updated_model(width + 1),
          errors(capacity),
          losses(capacity), correct(capacity),
          partials(checked_product(width + 2, blocks_for(capacity, threads, tile_limit))),
          gradient(width + 2), validation(2), invalid_update(1) {
        auto parameters = initial.weights;
        parameters.push_back(initial.bias);
        model.upload(parameters.data(), parameters.size());
    }

    void gather(const Dataset& data, std::size_t index, std::size_t position) {
        if (index >= data.n_samples) {
            throw std::out_of_range("CUDA batch sample index is out of range");
        }
        const double* row = data.features.data() + index * width;
        if (data.labels[index] > 1 ||
            !std::all_of(row, row + width, [](double value) { return std::isfinite(value); })) {
            throw std::invalid_argument("CUDA data requires finite features and binary labels");
        }
        std::copy_n(row, width, host_features.data() + position * width);
        host_labels[position] = data.labels[index];
    }

    void upload(std::size_t count) const {
        features.upload(host_features.data(), count * width);
        labels.upload(host_labels.data(), count);
    }

    void launch(std::size_t count, double learning_rate, bool validate) {
        const int tiles = blocks_for(count, threads, tile_limit);
        const std::size_t columns = validate ? 2 : width + 2;
        const auto blocks = static_cast<int>(std::min<std::size_t>(columns * tiles, grid_limit));
        predict<<<tiles, threads>>>(features.data(), labels.data(), model.data(), count, width,
                                    errors.data(), losses.data(), correct.data());
        check_cuda(cudaGetLastError(), "launch CUDA prediction");
        reduce_tiles<<<blocks, threads, threads * sizeof(double)>>>(
            features.data(), errors.data(), losses.data(), correct.data(), count, width,
            tiles, validate, partials.data());
        check_cuda(cudaGetLastError(), "launch CUDA tile reduction");
        const int final_blocks = blocks_for(columns, threads, grid_limit);
        finish_reduction<<<final_blocks, threads>>>(
            partials.data(), validate ? validation.data() : gradient.data(),
            validate ? nullptr : model.data(), updated_model.data(), columns, tiles,
            validate ? 1.0 : 1.0 / static_cast<double>(count),
            learning_rate, invalid_update.data());
        check_cuda(cudaGetLastError(), "launch CUDA final reduction and update");
    }

    std::size_t width;
    std::size_t capacity;
    int threads;
    std::vector<double> host_features;
    std::vector<std::uint8_t> host_labels;
    DeviceBuffer<double> features;
    DeviceBuffer<std::uint8_t> labels;
    DeviceBuffer<double> model, updated_model, errors, losses;
    DeviceBuffer<std::uint8_t> correct;
    DeviceBuffer<double> partials, gradient, validation;
    DeviceBuffer<int> invalid_update;
    Event start, stop;
    std::size_t last_batch = 0;
};

bool cuda_device_available() {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

CudaTrainer::CudaTrainer(const Model& initial_model, std::size_t capacity, int block_size)
    : impl_(std::make_unique<Impl>(initial_model, capacity, block_size)) {}

CudaTrainer::~CudaTrainer() = default;

BatchStepMetrics CudaTrainer::step(const Dataset& dataset, const std::vector<std::size_t>& indices,
                                   double learning_rate) {
    auto& gpu = *impl_;
    validate_shape(dataset, gpu.width);
    if (indices.empty() || indices.size() > gpu.capacity ||
        !std::isfinite(learning_rate) || learning_rate <= 0.0) {
        throw std::invalid_argument("invalid CUDA batch length or learning rate");
    }
    for (std::size_t position = 0; position < indices.size(); ++position) {
        gpu.gather(dataset, indices[position], position);
    }
    gpu.upload(indices.size());
    gpu.last_batch = 0;
    check_cuda(cudaMemset(gpu.invalid_update.data(), 0, sizeof(int)), "clear CUDA update status");
    gpu.start.record();
    gpu.launch(indices.size(), learning_rate, false);
    gpu.stop.record();
    check_cuda(cudaEventSynchronize(gpu.stop.get()), "wait for CUDA training kernels");
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, gpu.start.get(), gpu.stop.get()),
               "read CUDA kernel time");

    int invalid = 0;
    gpu.invalid_update.download(&invalid, 1);
    if (invalid != 0) {
        throw std::overflow_error("CUDA SGD update produced a non-finite parameter");
    }
    double mean_loss = 0.0;
    check_cuda(cudaMemcpy(&mean_loss, gpu.gradient.data() + gpu.width + 1, sizeof(mean_loss),
                          cudaMemcpyDeviceToHost), "download CUDA batch loss");
    gpu.model.swap_with(gpu.updated_model);
    gpu.last_batch = indices.size();
    return {mean_loss, static_cast<double>(milliseconds) / 1000.0};
}

ValidationMetrics CudaTrainer::evaluate(const Dataset& dataset) {
    auto& gpu = *impl_;
    validate_shape(dataset, gpu.width);
    double loss = 0.0;
    double correct = 0.0;
    for (std::size_t start = 0; start < dataset.n_samples;) {
        const auto count = std::min(gpu.capacity, dataset.n_samples - start);
        for (std::size_t position = 0; position < count; ++position) {
            gpu.gather(dataset, start + position, position);
        }
        gpu.upload(count);
        gpu.launch(count, 0.0, true);
        double sums[2]{};
        gpu.validation.download(sums, 2);
        loss += sums[0];
        correct += sums[1];
        start += count;
    }
    const double count = static_cast<double>(dataset.n_samples);
    return {loss / count, correct / count};
}

Model CudaTrainer::snapshot() const {
    std::vector<double> values(impl_->width + 1);
    impl_->model.download(values.data(), values.size());
    const double bias = values.back();
    values.pop_back();
    return {std::move(values), bias};
}

BatchGradient CudaTrainer::read_last_gradient() const {
    if (impl_->last_batch == 0) {
        throw std::logic_error("no completed CUDA batch");
    }
    std::vector<double> values(impl_->width + 2);
    impl_->gradient.download(values.data(), values.size());
    const double loss = values.back();
    values.pop_back();
    const double bias = values.back();
    values.pop_back();
    return {std::move(values), bias, loss, impl_->last_batch};
}

TrainingResult run_training_cuda(const Dataset& train, const Dataset& validation,
                                 const RunConfig& config) {
    validate_config(config);
    if (train.n_features == 0) {
        throw std::invalid_argument("CUDA training requires at least one feature");
    }
    validate_shape(train, train.n_features);
    validate_shape(validation, train.n_features);
    const auto capacity = std::min(std::max(train.n_samples, validation.n_samples), config.batch_size);
    CudaTrainer gpu({std::vector<double>(train.n_features, 0.0), 0.0}, capacity, config.cuda_block_size);
    TrainingSteps steps;
    steps.train_batch = [&](const auto& indices) { return gpu.step(train, indices, config.learning_rate); };
    steps.evaluate = [&] { return gpu.evaluate(validation); };
    steps.snapshot = [&] { return gpu.snapshot(); };
    return run_training_steps(train.n_samples, config, steps);
}

} // namespace logreg
