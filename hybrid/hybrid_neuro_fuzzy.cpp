#include "hybrid/hybrid_neuro_fuzzy.h"
#include "nn/trainer.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
Matrix toColumnMatrix(const std::vector<double>& y) {
    Matrix out;
    out.reserve(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        out.push_back(std::vector<double>(1, y[i]));
    }
    return out;
}
} // namespace

hybrid_neuro_fuzzy::hybrid_neuro_fuzzy(const std::vector<int>& hidden_layers,
                                       int output_size,
                                       const std::vector<std::string>& activations,
                                       const FuzzyModule& fuzzy,
                                       double learning_rate,
                                       int epochs,
                                       int batch_size)
    : hidden_layers_(hidden_layers),
      output_size_(output_size),
      activations_(activations),
      learning_rate_(learning_rate),
      epochs_(epochs),
      batch_size_(batch_size),
      fuzzy_(fuzzy) {}

void hybrid_neuro_fuzzy::buildFuzzyFromData(const Matrix& X) {
    const double NEG = -1e9, POS = 1e9;
    int num_features = static_cast<int>(X[0].size());
    fuzzy_ = FuzzyModule();

    // Auto-build 3 general fuzzy sets (Low, Medium, High) per feature using quartiles (robust to outliers)
    for (int col = 0; col < num_features; col++) {
        std::vector<double> col_vals;
        col_vals.reserve(X.size());
        for (size_t row = 0; row < X.size(); row++) {
            col_vals.push_back(X[row][col]);
        }
        std::sort(col_vals.begin(), col_vals.end());

        size_t n = col_vals.size();
        double mn = col_vals.front();
        double mx = col_vals.back();
        double q1 = col_vals[n / 4];
        double q2 = col_vals[n / 2];
        double q3 = col_vals[(3 * n) / 4];

        std::vector<FuzzySet> sets;
        if (q1 < q2 && q2 < q3) {
            sets = {
                {"Low",    NEG, NEG, q1, q2},
                {"Medium", q1,  q2,  q2, q3},
                {"High",   q2,  q3,  POS, POS}
            };
        } else if (mx - mn > 1e-9) {
            double mid = (mn + mx) / 2.0;
            sets = {
                {"Low",    NEG, NEG, mn,  mid},
                {"Medium", mn,  mid, mid, mx},
                {"High",   mid, mx,  POS, POS}
            };
        } else {
            // Constant feature fallback (prevents division by zero)
            sets = {
                {"Low",        NEG,        NEG, mn - 1.0, mn},
                {"Medium",     mn - 1.0,   mn,  mn,       mn + 1.0},
                {"High",       mn,         mn + 1.0, POS, POS}
            };
        }

        fuzzy_.addFeature("Feature_" + std::to_string(col), sets);
    }
}

void hybrid_neuro_fuzzy::buildNetwork() {
    std::vector<int> layer_sizes;
    layer_sizes.push_back(fuzzy_.numOutputs());
    for (int h : hidden_layers_) {
        layer_sizes.push_back(h);
    }
    layer_sizes.push_back(output_size_);

    nn_ = std::make_shared<NeuralNetwork>(
        layer_sizes, activations_, learning_rate_, epochs_, batch_size_
    );
}

bool hybrid_neuro_fuzzy::fit(const Matrix& X_train, const std::vector<double>& y_train) {
    if (X_train.empty() || X_train[0].empty()) {
        std::cerr << "Error: training data is empty.\n";
        return false;
    }

    if (X_train.size() != y_train.size()) {
        std::cerr << "Error: X_train and y_train sizes do not match.\n";
        return false;
    }

    // 1. If no FuzzyModule was given, auto-build one from X_train
    if (fuzzy_.numInputs() == 0) {
        buildFuzzyFromData(X_train);
    } else if (fuzzy_.numInputs() != static_cast<int>(X_train[0].size())) {
        std::cerr << "Error: FuzzyModule inputs (" << fuzzy_.numInputs()
                  << ") do not match dataset features (" << X_train[0].size() << ").\n";
        return false;
    }

    // 2. Build the NN with input size = fuzzy_.numOutputs()
    buildNetwork();

    // 3. Fuzzify training data (crisp -> fuzzy) and convert labels to (N x 1)
    Matrix X_train_fuzzy = fuzzy_.transform(X_train);
    Matrix y_train_mat = toColumnMatrix(y_train);

    // 4. Train the Neural Network via Member 2's Trainer
    try {
        (void)Trainer::fit(*nn_, X_train_fuzzy, y_train_mat);
    } catch (const std::exception& ex) {
        std::cerr << "Error during Trainer::fit: " << ex.what() << "\n";
        nn_.reset();
        return false;
    }

    return true;
}

Matrix hybrid_neuro_fuzzy::predict(const Matrix& X) const {
    if (!nn_) {
        std::cerr << "Error: call fit() or load() before predict().\n";
        return {};
    }

    if (X.empty() || X[0].empty()) {
        std::cerr << "Error: input data for predict() is empty.\n";
        return {};
    }

    if (static_cast<int>(X[0].size()) != fuzzy_.numInputs()) {
        std::cerr << "Error: input feature count (" << X[0].size()
                  << ") does not match FuzzyModule inputs (" << fuzzy_.numInputs() << ").\n";
        return {};
    }

    // Sequential: crisp data -> fuzzification -> neural network
    Matrix fuzzy_data = fuzzy_.transform(X);
    return nn_->predict(fuzzy_data);
}

double hybrid_neuro_fuzzy::predictRow(const std::vector<double>& row) const {
    if (!nn_) {
        std::cerr << "Error: call fit() or load() before predictRow().\n";
        return 0.0;
    }

    if (static_cast<int>(row.size()) != fuzzy_.numInputs()) {
        std::cerr << "Error: row size does not match FuzzyModule inputs.\n";
        return 0.0;
    }

    std::vector<double> fuzzy_row = fuzzy_.transformRow(row);
    Matrix input = { fuzzy_row };
    Matrix out = nn_->predict(input);

    if (out.empty() || out[0].empty()) {
        std::cerr << "Error: network returned empty prediction.\n";
        return 0.0;
    }

    return out[0][0];
}

void hybrid_neuro_fuzzy::evaluate(const Matrix& X_test, const std::vector<double>& y_test) const {
    if (!nn_) {
        std::cerr << "Error: call fit() or load() before evaluate().\n";
        return;
    }

    if (X_test.empty() || X_test[0].empty() || X_test.size() != y_test.size()) {
        std::cerr << "Error: invalid test data for evaluate().\n";
        return;
    }

    if (static_cast<int>(X_test[0].size()) != fuzzy_.numInputs()) {
        std::cerr << "Error: test feature count does not match FuzzyModule inputs.\n";
        return;
    }

    Matrix X_test_fuzzy = fuzzy_.transform(X_test);
    Matrix y_test_mat = toColumnMatrix(y_test);

    try {
        // Trainer::evaluate takes non-const NeuralNetwork&; const_cast avoids changing the .h signature.
        EvaluationResult res = Trainer::evaluate(const_cast<NeuralNetwork&>(*nn_), X_test_fuzzy, y_test_mat);
        std::cout << res.to_string() << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error during Trainer::evaluate: " << ex.what() << "\n";
    }
}

bool hybrid_neuro_fuzzy::save(const std::string& model_path) const {
    if (!nn_) {
        std::cerr << "Error: no trained network to save.\n";
        return false;
    }

    try {
        Trainer::save(*nn_, model_path);
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "Error during Trainer::save: " << ex.what() << "\n";
        return false;
    }
}

bool hybrid_neuro_fuzzy::load(const std::string& model_path) {
    if (fuzzy_.numInputs() == 0) {
        std::cerr << "Error: initialize FuzzyModule before loading the hybrid model.\n";
        return false;
    }

    try {
        NeuralNetwork loaded = Trainer::load(model_path);
        const auto& sizes = loaded.config().layer_sizes;
        if (sizes.empty() || sizes.front() != fuzzy_.numOutputs()) {
            std::cerr << "Error: loaded network input size does not match FuzzyModule outputs.\n";
            nn_.reset();
            return false;
        }
        nn_ = std::make_shared<NeuralNetwork>(std::move(loaded));
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "Error during Trainer::load: " << ex.what() << "\n";
        nn_.reset();
        return false;
    }
}

bool hybrid_neuro_fuzzy::isFitted() const {
    return nn_ != nullptr;
}

NeuralNetwork& hybrid_neuro_fuzzy::network() {
    if (!nn_) {
        throw std::runtime_error("Error: NeuralNetwork is not initialized. Call fit() or load() first.");
    }
    return *nn_;
}

const FuzzyModule& hybrid_neuro_fuzzy::fuzzy() const {
    return fuzzy_;
}

HybridResult runHybridPipeline(const Matrix& X_train,
                               const std::vector<double>& y_train,
                               const Matrix& X_test,
                               const std::vector<int>& hidden_layers,
                               int output_size,
                               const std::vector<std::string>& activations,
                               const FuzzyModule& fuzzy,
                               double learning_rate,
                               int epochs,
                               int batch_size) {
    HybridResult result;
    result.model = hybrid_neuro_fuzzy(
        hidden_layers, output_size, activations, fuzzy, learning_rate, epochs, batch_size
    );

    if (!result.model.fit(X_train, y_train)) {
        result.success = false;
        return result;
    }

    result.predictions = result.model.predict(X_test);
    result.success = !result.predictions.empty();

    return result;
}