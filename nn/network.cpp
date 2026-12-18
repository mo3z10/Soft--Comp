// network.cpp  (Members 1 + 2)
#include "network.h"

#include <sstream>
#include <stdexcept>

NeuralNetwork::NeuralNetwork(const std::vector<int>& layer_sizes,
                             const std::vector<std::string>& activations,
                             double learning_rate, int epochs, int batch_size)
    : config_(layer_sizes, activations, learning_rate, epochs, batch_size) {
    build();
}

NeuralNetwork::NeuralNetwork(const Config& config) : config_(config) {
    build();
}

void NeuralNetwork::build() {
    config_.validate();                 // throws if the settings are wrong
    rng_.seed(config_.seed);

    layers_.clear();
    for (size_t i = 0; i + 1 < config_.layer_sizes.size(); i++) {
        layers_.push_back(Layer(config_.layer_sizes[i],
                                config_.layer_sizes[i + 1],
                                config_.activations[i],
                                rng_));
    }
}

Matrix NeuralNetwork::forward(const Matrix& X) {
    if (X.empty()) throw std::invalid_argument("NeuralNetwork::forward: empty input");
    if ((int)X[0].size() != config_.layer_sizes[0])
        throw std::invalid_argument("NeuralNetwork::forward: input has wrong number of features");

    Matrix a = X;
    for (size_t i = 0; i < layers_.size(); i++)
        a = layers_[i].forward(a);
    return a;
}

Matrix NeuralNetwork::predict(const Matrix& X) {
    return forward(X);
}

int NeuralNetwork::num_parameters() const {
    int total = 0;
    for (size_t i = 0; i < layers_.size(); i++)
        total += (layers_[i].n_in() + 1) * layers_[i].n_out();   // +1 = the bias weights
    return total;
}

std::string NeuralNetwork::summary() const {
    std::ostringstream s;
    s << "NeuralNetwork\n";
    for (size_t i = 0; i < layers_.size(); i++)
        s << "  layer " << i + 1 << ": " << layers_[i].n_in() << " -> " << layers_[i].n_out()
          << "  (" << layers_[i].activation_name() << ")\n";
    s << "  parameters: " << num_parameters() << "\n";
    return s.str();
}
// Member 2 Add
void NeuralNetwork::backward(const Matrix& grad_out) {
    Matrix grad = grad_out;
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
        grad = layers_[i].backward(grad);
    }
}

void NeuralNetwork::update() {
    for (auto& layer : layers_) {
        layer.update(config_.learning_rate);
    }
}
