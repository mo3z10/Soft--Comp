#include "hybrid/hybrid_neuro_fuzzy.h"
#include <iostream>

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
    int num_features = (int)X[0].size();
    fuzzy_ = FuzzyModule();

    // Auto-build 3 general fuzzy sets (Low, Medium, High) per feature from X min/max
    for (int col = 0; col < num_features; col++) {
        double mn = X[0][col];
        double mx = X[0][col];

        for (size_t row = 1; row < X.size(); row++) {
            if (X[row][col] < mn) mn = X[row][col];
            if (X[row][col] > mx) mx = X[row][col];
        }

        double mid = (mn + mx) / 2.0;

        std::vector<FuzzySet> sets = {
            {"Low",    NEG, NEG, mn,  mid},
            {"Medium", mn,  mid, mid, mx},
            {"High",   mid, mx,  POS, POS}
        };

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

void hybrid_neuro_fuzzy::fit(const Matrix& X_train, const std::vector<double>& y_train) {
    if (X_train.empty() || X_train[0].empty()) {
        std::cerr << "Error: training data is empty.\n";
        return;
    }

    // 1. If no FuzzyModule was given, auto-build one from X_train
    if (fuzzy_.numInputs() == 0) {
        buildFuzzyFromData(X_train);
    } else if (fuzzy_.numInputs() != (int)X_train[0].size()) {
        std::cerr << "Error: FuzzyModule inputs do not match dataset features.\n";
        return;
    }

    // 2. Build the NN with input size = fuzzy_.numOutputs()
    buildNetwork();

    // 3. Fuzzify training data (crisp -> fuzzy)
    Matrix X_train_fuzzy = fuzzy_.transform(X_train);

    // 4. Train the Neural Network on the fuzzified data
    // TODO (Member 2): Call NN training here using (*nn_), X_train_fuzzy, and y_train
    (void)X_train_fuzzy;
    (void)y_train;
}

Matrix hybrid_neuro_fuzzy::predict(const Matrix& X) {
    if (!nn_) {
        std::cerr << "Error: call fit() before predict().\n";
        return {};
    }

    // Sequential: crisp data -> fuzzification -> neural network
    Matrix fuzzy_data = fuzzy_.transform(X);
    return nn_->predict(fuzzy_data);
}

double hybrid_neuro_fuzzy::predictRow(const std::vector<double>& row) {
    if (!nn_) {
        std::cerr << "Error: call fit() before predictRow().\n";
        return 0.0;
    }

    std::vector<double> fuzzy_row = fuzzy_.transformRow(row);
    Matrix input = { fuzzy_row };
    return nn_->predict(input)[0][0];
}

NeuralNetwork& hybrid_neuro_fuzzy::network() {
    return *nn_;
}

const FuzzyModule& hybrid_neuro_fuzzy::fuzzy() const {
    return fuzzy_;
}

// =========================================================================
// Last function: One-call general pipeline to run from main()
// =========================================================================
Matrix runHybridPipeline(const Matrix& X_train,
                         const std::vector<double>& y_train,
                         const Matrix& X_test,
                         const std::vector<int>& hidden_layers,
                         int output_size,
                         const std::vector<std::string>& activations,
                         const FuzzyModule& fuzzy,
                         double learning_rate,
                         int epochs,
                         int batch_size) {
    hybrid_neuro_fuzzy model(
        hidden_layers, output_size, activations, fuzzy, learning_rate, epochs, batch_size
    );

    model.fit(X_train, y_train);
    Matrix predictions = model.predict(X_test);

    // TODO (Member 2): Evaluate predictions and save/load the trained model here

    return predictions;
}
/**
 * How to run this file:
 * ----------------------
 * // Way 1: 100% automatic on ANY dataset (builds fuzzy sets from X_train)
Matrix preds_auto = runHybridPipeline(
    loader.XTrain(), loader.yTrain(), loader.XTest(),
    {16, 8}, 1, {"relu", "relu", "sigmoid"}
);

// Way 2: Pass Member 3's custom FuzzyModule when you have domain thresholds
Matrix preds_diabetes = runHybridPipeline(
    loader.XTrain(), loader.yTrain(), loader.XTest(),
    {16, 8}, 1, {"relu", "relu", "sigmoid"},
    FuzzyModule::diabetes()
);
 *
 */