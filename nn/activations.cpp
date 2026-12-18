/*
#include "activations.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace std;
template <typename F>
static Matrix apply_ele(const Matrix& z, F f) {
    Matrix out = z;
    for (size_t i = 0; i < out.size(); i++)
        for (size_t j = 0; j < out[i].size(); j++)
            out[i][j] = f(z[i][j]);
    return out;
}

Matrix Activation::backward(const Matrix& z, const Matrix& grad_out) const {
    Matrix d = derivative(z);
    for (size_t i = 0; i < d.size(); i++)
        for (size_t j = 0; j < d[i].size(); j++)
            d[i][j] *= grad_out[i][j];
    return d;
}


static double sigmoid_scalar(double x) {

    if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
    double e = std::exp(x);
    return e / (1.0 + e);
}

Matrix Sigmoid::forward(const Matrix& z) const {
    return apply(z, sigmoid_scalar);
}

Matrix Sigmoid::derivative(const Matrix& z) const {
    return apply(z, [](double x) {
        double s = sigmoid_scalar(x);
        return s * (1.0 - s);
    });
}

// ---------- ReLU ----------
Matrix ReLU::forward(const Matrix& z) const {
    return apply(z, [](double x) { return x > 0.0 ? x : 0.0; });
}

Matrix ReLU::derivative(const Matrix& z) const {
    return apply(z, [](double x) { return x > 0.0 ? 1.0 : 0.0; });
}

// ---------- Tanh ----------
Matrix Tanh::forward(const Matrix& z) const {
    return apply(z, [](double x) { return std::tanh(x); });
}

Matrix Tanh::derivative(const Matrix& z) const {
    return apply(z, [](double x) {
        double t = std::tanh(x);
        return 1.0 - t * t;
    });
}

// ---------- Linear ----------
Matrix Linear::forward(const Matrix& z) const {
    return z;
}

Matrix Linear::derivative(const Matrix& z) const {
    return apply(z, [](double) { return 1.0; });
}

// ---------- Softmax (row-wise) ----------
Matrix Softmax::forward(const Matrix& z) const {
    Matrix out = z;
    for (size_t i = 0; i < z.size(); i++) {
        // subtract the row max for numerical stability
        double mx = *std::max_element(z[i].begin(), z[i].end());
        double sum = 0.0;
        for (size_t j = 0; j < z[i].size(); j++) {
            out[i][j] = std::exp(z[i][j] - mx);
            sum += out[i][j];
        }
        for (size_t j = 0; j < z[i].size(); j++)
            out[i][j] /= sum;
    }
    return out;
}

Matrix Softmax::derivative(const Matrix& z) const {
    Matrix s = forward(z);
    return apply(s, [](double v) { return v * (1.0 - v); });
}

Matrix Softmax::backward(const Matrix& z, const Matrix& grad_out) const {
    Matrix s = forward(z);
    Matrix dz = s;
    for (size_t i = 0; i < s.size(); i++) {
        double dot = 0.0;
        for (size_t j = 0; j < s[i].size(); j++)
            dot += grad_out[i][j] * s[i][j];
        for (size_t j = 0; j < s[i].size(); j++)
            dz[i][j] = s[i][j] * (grad_out[i][j] - dot);
    }
    return dz;
}

// ---------- factory ----------
std::shared_ptr<Activation> make_activation(const std::string& name) {
    if (name == "sigmoid") return std::make_shared<Sigmoid>();
    if (name == "relu")    return std::make_shared<ReLU>();
    if (name == "tanh")    return std::make_shared<Tanh>();
    if (name == "linear")  return std::make_shared<Linear>();
    if (name == "softmax") return std::make_shared<Softmax>();
    throw std::invalid_argument("Unknown activation: " + name);
}
*/
#include "activations.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace std;

template <typename F>
static Matrix apply_elem(const Matrix& z, F f) {
    Matrix out = z;
    for (size_t i = 0; i < out.size(); i++)
        for (size_t j = 0; j < out[i].size(); j++)
            out[i][j] = f(z[i][j]);
    return out;
}

Matrix Activation::backward(const Matrix& z, const Matrix& grad_out) const {
    Matrix d = derivative(z);
    for (size_t i = 0; i < d.size(); i++)
        for (size_t j = 0; j < d[i].size(); j++)
            d[i][j] *= grad_out[i][j];
    return d;
}

static double sigmoid_scalar(double x) {
    if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
    double e = std::exp(x);
    return e / (1.0 + e);
}

Matrix Sigmoid::forward(const Matrix& z) const {
    return apply_elem(z, sigmoid_scalar);
}

Matrix Sigmoid::derivative(const Matrix& z) const {
    return apply_elem(z, [](double x) {
        double s = sigmoid_scalar(x);
        return s * (1.0 - s);
    });
}

// ---------- ReLU ----------
Matrix ReLU::forward(const Matrix& z) const {
    return apply_elem(z, [](double x) { return x > 0.0 ? x : 0.0; });
}

Matrix ReLU::derivative(const Matrix& z) const {
    return apply_elem(z, [](double x) { return x > 0.0 ? 1.0 : 0.0; });
}

// ---------- Tanh ----------
Matrix Tanh::forward(const Matrix& z) const {
    return apply_elem(z, [](double x) { return std::tanh(x); });
}

Matrix Tanh::derivative(const Matrix& z) const {
    return apply_elem(z, [](double x) {
        double t = std::tanh(x);
        return 1.0 - t * t;
    });
}

// ---------- Linear ----------
Matrix Linear::forward(const Matrix& z) const {
    return z;
}

Matrix Linear::derivative(const Matrix& z) const {
    return apply_elem(z, [](double) { return 1.0; });
}

// ---------- Softmax (row-wise) ----------
Matrix Softmax::forward(const Matrix& z) const {
    Matrix out = z;
    for (size_t i = 0; i < z.size(); i++) {
        // subtract the row max for numerical stability
        double mx = *std::max_element(z[i].begin(), z[i].end());
        double sum = 0.0;
        for (size_t j = 0; j < z[i].size(); j++) {
            out[i][j] = std::exp(z[i][j] - mx);
            sum += out[i][j];
        }
        for (size_t j = 0; j < z[i].size(); j++)
            out[i][j] /= sum;
    }
    return out;
}

Matrix Softmax::derivative(const Matrix& z) const {
    Matrix s = forward(z);
    return apply_elem(s, [](double v) { return v * (1.0 - v); });
}

Matrix Softmax::backward(const Matrix& z, const Matrix& grad_out) const {
    Matrix s = forward(z);
    Matrix dz = s;
    for (size_t i = 0; i < s.size(); i++) {
        double dot = 0.0;
        for (size_t j = 0; j < s[i].size(); j++)
            dot += grad_out[i][j] * s[i][j];
        for (size_t j = 0; j < s[i].size(); j++)
            dz[i][j] = s[i][j] * (grad_out[i][j] - dot);
    }
    return dz;
}

// ---------- factory ----------
std::shared_ptr<Activation> make_activation(const std::string& name) {
    if (name == "sigmoid") return std::make_shared<Sigmoid>();
    if (name == "relu")    return std::make_shared<ReLU>();
    if (name == "tanh")    return std::make_shared<Tanh>();
    if (name == "linear")  return std::make_shared<Linear>();
    if (name == "softmax") return std::make_shared<Softmax>();
    throw std::invalid_argument("Unknown activation: " + name);
}
