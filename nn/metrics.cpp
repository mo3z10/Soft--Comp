#include "metrics.h"
#include <algorithm>
#include <cmath>
#include <sstream>

static int argmax_row(const std::vector<double>& row) {
    return static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin());
}

std::string EvaluationResult::to_string() const {
    std::ostringstream oss;
    oss << "Loss: " << loss
        << " | Acc: " << accuracy << " Prec: " << precision
        << " Rec: " << recall << " F1: " << f1
        << " | MSE: " << mse << " RMSE: " << rmse << " R2: " << r2;
    return oss.str();
}

namespace Metrics {

double accuracy(const Matrix& y_pred, const Matrix& y_true) {
    size_t n = y_pred.size();
    if (n == 0) return 0.0;
    size_t cols = y_pred[0].size();
    int correct = 0;

    for (size_t i = 0; i < n; ++i) {
        if (cols == 1) {
            int pred = (y_pred[i][0] >= 0.5) ? 1 : 0;
            int truth = (y_true[i][0] >= 0.5) ? 1 : 0;
            if (pred == truth) correct++;
        } else {
            if (argmax_row(y_pred[i]) == argmax_row(y_true[i])) correct++;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(n);
}

// Binary classification (للـ single output) أو Macro-average (للـ multi-class)
static void binary_counts(const Matrix& y_pred, const Matrix& y_true, int& tp, int& fp, int& fn) {
    tp = fp = fn = 0;
    size_t n = y_pred.size();
    for (size_t i = 0; i < n; ++i) {
        int pred = (y_pred[i][0] >= 0.5) ? 1 : 0;
        int truth = (y_true[i][0] >= 0.5) ? 1 : 0;
        if (pred == 1 && truth == 1) tp++;
        else if (pred == 1 && truth == 0) fp++;
        else if (pred == 0 && truth == 1) fn++;
    }
}

double precision(const Matrix& y_pred, const Matrix& y_true) {
    if (y_pred.empty()) return 0.0;
    size_t cols = y_pred[0].size();
    if (cols == 1) {
        int tp, fp, fn;
        binary_counts(y_pred, y_true, tp, fp, fn);
        return (tp + fp == 0) ? 0.0 : static_cast<double>(tp) / (tp + fp);
    }
    // Macro precision for multi-class
    double total = 0.0;
    for (size_t c = 0; c < cols; ++c) {
        int tp = 0, fp = 0;
        for (size_t i = 0; i < y_pred.size(); ++i) {
            int pred_c = argmax_row(y_pred[i]);
            int true_c = argmax_row(y_true[i]);
            if (pred_c == static_cast<int>(c) && true_c == static_cast<int>(c)) tp++;
            else if (pred_c == static_cast<int>(c) && true_c != static_cast<int>(c)) fp++;
        }
        total += (tp + fp == 0) ? 0.0 : static_cast<double>(tp) / (tp + fp);
    }
    return total / static_cast<double>(cols);
}

double recall(const Matrix& y_pred, const Matrix& y_true) {
    if (y_pred.empty()) return 0.0;
    size_t cols = y_pred[0].size();
    if (cols == 1) {
        int tp, fp, fn;
        binary_counts(y_pred, y_true, tp, fp, fn);
        return (tp + fn == 0) ? 0.0 : static_cast<double>(tp) / (tp + fn);
    }
    // Macro recall for multi-class
    double total = 0.0;
    for (size_t c = 0; c < cols; ++c) {
        int tp = 0, fn = 0;
        for (size_t i = 0; i < y_pred.size(); ++i) {
            int pred_c = argmax_row(y_pred[i]);
            int true_c = argmax_row(y_true[i]);
            if (pred_c == static_cast<int>(c) && true_c == static_cast<int>(c)) tp++;
            else if (pred_c != static_cast<int>(c) && true_c == static_cast<int>(c)) fn++;
        }
        total += (tp + fn == 0) ? 0.0 : static_cast<double>(tp) / (tp + fn);
    }
    return total / static_cast<double>(cols);
}

double f1_score(const Matrix& y_pred, const Matrix& y_true) {
    double p = precision(y_pred, y_true);
    double r = recall(y_pred, y_true);
    return (p + r == 0.0) ? 0.0 : (2.0 * p * r) / (p + r);
}

double mse(const Matrix& y_pred, const Matrix& y_true) {
    if (y_pred.empty()) return 0.0;
    size_t rows = y_pred.size(), cols = y_pred[0].size();
    double sum = 0.0;
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) {
            double d = y_pred[i][j] - y_true[i][j];
            sum += d * d;
        }
    return sum / static_cast<double>(rows * cols);
}

double rmse(const Matrix& y_pred, const Matrix& y_true) {
    return std::sqrt(mse(y_pred, y_true));
}

double r2_score(const Matrix& y_pred, const Matrix& y_true) {
    if (y_pred.empty()) return 0.0;
    size_t rows = y_pred.size(), cols = y_pred[0].size();
    double mean = 0.0;
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) mean += y_true[i][j];
    mean /= static_cast<double>(rows * cols);

    double ss_res = 0.0, ss_tot = 0.0;
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) {
            double d = y_pred[i][j] - y_true[i][j];
            double t = y_true[i][j] - mean;
            ss_res += d * d;
            ss_tot += t * t;
        }
    return (ss_tot == 0.0) ? 0.0 : (1.0 - ss_res / ss_tot);
}

} // namespace Metrics
