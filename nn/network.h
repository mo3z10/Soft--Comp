// network.h  (Members 1 + 2)
// The neural network: a stack of Layer objects built from a Config.
#ifndef NETWORK_H
#define NETWORK_H

#include <random>
#include <string>
#include <vector>


#include "config.h"
#include "layer.h"

class NeuralNetwork {
public:
    // Same arguments as the shared interface in the work-division sheet
    NeuralNetwork(const std::vector<int>& layer_sizes,
                  const std::vector<std::string>& activations,
                  double learning_rate = 0.1,
                  int epochs = 100,
                  int batch_size = 32);

    // Or build directly from a full Config (loss, seed, ...)
    explicit NeuralNetwork(const Config& config);

    // ---- Member 1: forward propagation ----
    // X: (n_samples x n_inputs)  ->  (n_samples x n_outputs)
    Matrix forward(const Matrix& X);
    Matrix predict(const Matrix& X);

    // ---- Used by Member 2's training code ----
    // grad_out = dL/d(output) of the last layer. Fills the gradients of every layer.
    void backward(const Matrix& grad_out);
    // One gradient-descent step on all layers (uses config learning_rate)
    void update();

    // Access to the pieces (needed for save/load, gradient checking, GA weight encoding)
    Config& config() { return config_; }
    const Config& config() const { return config_; }
    std::vector<Layer>& layers() { return layers_; }
    const std::vector<Layer>& layers() const { return layers_; }
    int num_layers() const { return (int)layers_.size(); }

    // Total number of weights (bias weights included)
    int num_parameters() const;

    // Text summary of the architecture
    std::string summary() const;

private:
    Config config_;
    std::mt19937 rng_;
    std::vector<Layer> layers_;

    void build();
};

#endif