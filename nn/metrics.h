#ifndef METRICS_H
#define METRICS_H

#include "activations.h"
#include <string>

struct EvaluationResult {
    double loss = 0.0;
    // Classification
    double accuracy = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
    // Regression
    double mse = 0.0;
    double rmse = 0.0;
    double r2 = 0.0;

    std::string to_string() const;
};

namespace Metrics {
    double accuracy(const Matrix& y_pred, const Matrix& y_true);
    double precision(const Matrix& y_pred, const Matrix& y_true);
    double recall(const Matrix& y_pred, const Matrix& y_true);
    double f1_score(const Matrix& y_pred, const Matrix& y_true);

    double mse(const Matrix& y_pred, const Matrix& y_true);
    double rmse(const Matrix& y_pred, const Matrix& y_true);
    double r2_score(const Matrix& y_pred, const Matrix& y_true);
}

#endif
