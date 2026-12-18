#include "Loss.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

// ===================== MSE =====================
double MSE::compute(const Matrix& y_pred, const Matrix& y_true) const {
    if (y_pred.empty() || y_pred.size() != y_true.size() ||
        y_pred[0].size() != y_true[0].size()) {
        throw invalid_argument("MSE compute: shape mismatch");
    }

    size_t rows = y_pred.size();
    size_t cols = y_pred[0].size();
    double sum = 0.0;

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            double diff = y_pred[i][j] - y_true[i][j];
            sum += diff * diff;
        }
    }
    return sum / (static_cast<double>(rows) * static_cast<double>(cols));
}

Matrix MSE::derivative(const Matrix& y_pred, const Matrix& y_true) const {
    if (y_pred.empty() || y_pred.size() != y_true.size() ||
        y_pred[0].size() != y_true[0].size()) {
        throw invalid_argument("MSE derivative: shape mismatch");
    }

    size_t rows = y_pred.size();
    size_t cols = y_pred[0].size();
    double factor = 2.0 / (static_cast<double>(rows) * static_cast<double>(cols));

    Matrix grad(rows, vector<double>(cols, 0.0));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            grad[i][j] = factor * (y_pred[i][j] - y_true[i][j]);
        }
    }
    return grad;
}

// ===================== CrossEntropy =====================
double CrossEntropy::compute(const Matrix& y_pred, const Matrix& y_true) const {
    if (y_pred.empty() || y_pred.size() != y_true.size() ||
        y_pred[0].size() != y_true[0].size()) {
        throw invalid_argument("CrossEntropy compute: shape mismatch");
    }

    const double eps = 1e-12; // عشان نتجنب log(0)
    size_t rows = y_pred.size();
    size_t cols = y_pred[0].size();
    double sum = 0.0;

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            double p = max(eps, min(1.0 - eps, y_pred[i][j]));
            if (cols == 1) {
                // Binary Cross-Entropy
                sum += -(y_true[i][j] * log(p) + (1.0 - y_true[i][j]) * log(1.0 - p));
            } else {
                // Categorical Cross-Entropy
                sum += -y_true[i][j] * log(p);
            }
        }
    }
    return sum / static_cast<double>(rows);
}

Matrix CrossEntropy::derivative(const Matrix& y_pred, const Matrix& y_true) const {
    if (y_pred.empty() || y_pred.size() != y_true.size() ||
        y_pred[0].size() != y_true[0].size()) {
        throw invalid_argument("CrossEntropy derivative: shape mismatch");
    }

    const double eps = 1e-12;
    size_t rows = y_pred.size();
    size_t cols = y_pred[0].size();
    double inv_n = 1.0 / static_cast<double>(rows);

    Matrix grad(rows, vector<double>(cols, 0.0));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            double p = max(eps, min(1.0 - eps, y_pred[i][j]));
            if (cols == 1) {
                // Binary Cross-Entropy derivative
                grad[i][j] = inv_n * (-(y_true[i][j] / p) + ((1.0 - y_true[i][j]) / (1.0 - p)));
            } else {
                // Categorical Cross-Entropy derivative
                grad[i][j] = inv_n * (-y_true[i][j] / p);
            }
        }
    }
    return grad;
}

// ===================== Factory =====================
shared_ptr<Loss> make_loss(const string& name) {
    string lower = name;
    transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "mse") return make_shared<MSE>();
    if (lower == "cross_entropy" || lower == "crossentropy" || lower == "ce") {
        return make_shared<CrossEntropy>();
    }
    throw invalid_argument("Unknown loss function: " + name);
}
