#include "trainer.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

std::vector<double> Trainer::fit(NeuralNetwork& net, const Matrix& X, const Matrix& y) {
    Config& cfg = net.config();
    auto loss_fn = make_loss(cfg.loss);
    std::vector<double> loss_history;

    size_t n_samples = X.size();
    if (n_samples == 0 || n_samples != y.size()) {
        throw std::invalid_argument("Trainer::fit: invalid X/y dimensions");
    }

    size_t batch_size = (cfg.batch_size <= 0 || static_cast<size_t>(cfg.batch_size) > n_samples)
                            ? n_samples
                            : static_cast<size_t>(cfg.batch_size);

    std::vector<size_t> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(cfg.seed);

    for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), rng);
        double epoch_loss = 0.0;
        int num_batches = 0;

        for (size_t start = 0; start < n_samples; start += batch_size) {
            size_t end = std::min(start + batch_size, n_samples);
            Matrix X_batch, y_batch;
            X_batch.reserve(end - start);
            y_batch.reserve(end - start);

            for (size_t k = start; k < end; ++k) {
                X_batch.push_back(X[indices[k]]);
                y_batch.push_back(y[indices[k]]);
            }

            Matrix y_pred = net.forward(X_batch);
            epoch_loss += loss_fn->compute(y_pred, y_batch);
            Matrix grad_out = loss_fn->derivative(y_pred, y_batch);

            net.backward(grad_out);
            net.update();
            num_batches++;
        }

        double avg_loss = epoch_loss / static_cast<double>(num_batches);
        loss_history.push_back(avg_loss);

        if (cfg.verbose && (epoch == 0 || (epoch + 1) % 10 == 0 || epoch == cfg.epochs - 1)) {
            std::cout << "Epoch " << (epoch + 1) << "/" << cfg.epochs
                      << " - Loss: " << avg_loss << "\n";
        }
    }

    return loss_history;
}

EvaluationResult Trainer::evaluate(NeuralNetwork& net, const Matrix& X, const Matrix& y) {
    auto loss_fn = make_loss(net.config().loss);
    Matrix y_pred = net.predict(X);

    EvaluationResult res;
    res.loss = loss_fn->compute(y_pred, y);
    res.accuracy = Metrics::accuracy(y_pred, y);
    res.precision = Metrics::precision(y_pred, y);
    res.recall = Metrics::recall(y_pred, y);
    res.f1 = Metrics::f1_score(y_pred, y);
    res.mse = Metrics::mse(y_pred, y);
    res.rmse = Metrics::rmse(y_pred, y);
    res.r2 = Metrics::r2_score(y_pred, y);
    return res;
}

double Trainer::gradient_check(NeuralNetwork& net, const Matrix& X, const Matrix& y, double eps) {
    auto loss_fn = make_loss(net.config().loss);

    // 1. Analytical gradient
    Matrix y_pred = net.forward(X);
    Matrix grad_out = loss_fn->derivative(y_pred, y);
    net.backward(grad_out);

    double max_rel_error = 0.0;
    auto& layers = net.layers();

    for (size_t l = 0; l < layers.size(); ++l) {
        Matrix& W = layers[l].weights;
        const Matrix& dW = layers[l].grad_weights;

        for (size_t i = 0; i < W.size(); ++i) {
            for (size_t j = 0; j < W[i].size(); ++j) {
                double orig = W[i][j];

                W[i][j] = orig + eps;
                double loss_plus = loss_fn->compute(net.forward(X), y);

                W[i][j] = orig - eps;
                double loss_minus = loss_fn->compute(net.forward(X), y);

                W[i][j] = orig;

                double num_grad = (loss_plus - loss_minus) / (2.0 * eps);
                double ana_grad = dW[i][j];

                double diff = std::abs(num_grad - ana_grad);
                double denom = std::max(std::abs(num_grad), std::abs(ana_grad));
                double rel_err = (denom < 1e-7) ? diff : (diff / denom);
                if (rel_err > max_rel_error) max_rel_error = rel_err;
            }
        }
    }
    return max_rel_error;
}

void Trainer::save(const NeuralNetwork& net, const std::string& path) {
    std::ofstream out(path);
    if (!out.is_open()) throw std::runtime_error("Cannot open file for saving: " + path);

    const Config& cfg = net.config();
    out << std::setprecision(15);

    // Save layer_sizes
    out << cfg.layer_sizes.size() << "\n";
    for (int s : cfg.layer_sizes) out << s << " ";
    out << "\n";

    // Save activations
    out << cfg.activations.size() << "\n";
    for (const auto& a : cfg.activations) out << a << " ";
    out << "\n";

    // Save hyperparameters
    out << cfg.learning_rate << " " << cfg.epochs << " " << cfg.batch_size << " "
        << cfg.loss << " " << cfg.seed << " " << (cfg.verbose ? 1 : 0) << "\n";

    // Save weights for each layer
    for (const auto& layer : net.layers()) {
        out << layer.weights.size() << " " << layer.weights[0].size() << "\n";
        for (const auto& row : layer.weights) {
            for (double w : row) out << w << " ";
            out << "\n";
        }
    }
    out.close();
}

NeuralNetwork Trainer::load(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) throw std::runtime_error("Cannot open file for loading: " + path);

    size_t n_sizes = 0;
    in >> n_sizes;
    std::vector<int> sizes(n_sizes);
    for (size_t i = 0; i < n_sizes; ++i) in >> sizes[i];

    size_t n_acts = 0;
    in >> n_acts;
    std::vector<std::string> acts(n_acts);
    for (size_t i = 0; i < n_acts; ++i) in >> acts[i];

    double lr;
    int epochs, batch_size, verbose_flag;
    std::string loss_name;
    unsigned int seed;
    in >> lr >> epochs >> batch_size >> loss_name >> seed >> verbose_flag;

    Config cfg(sizes, acts, lr, epochs, batch_size);
    cfg.loss = loss_name;
    cfg.seed = seed;
    cfg.verbose = (verbose_flag != 0);

    NeuralNetwork net(cfg);

    for (auto& layer : net.layers()) {
        size_t rows = 0, cols = 0;
        in >> rows >> cols;
        layer.weights.assign(rows, std::vector<double>(cols, 0.0));
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) in >> layer.weights[i][j];
        }
    }
    in.close();
    return net;
}
