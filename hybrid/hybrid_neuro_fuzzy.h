#ifndef HYBRID_NEURO_FUZZY_H
#define HYBRID_NEURO_FUZZY_H

#include <memory>
#include <string>
#include <vector>
#include "hybrid/fuzzy_module.h"
#include "nn/network.h"

class hybrid_neuro_fuzzy {
public:
    // General constructor: pass a custom FuzzyModule OR leave it empty to auto-build from data
    hybrid_neuro_fuzzy(const std::vector<int>& hidden_layers,
                       int output_size,
                       const std::vector<std::string>& activations,
                       const FuzzyModule& fuzzy = FuzzyModule(),
                       double learning_rate = 0.01,
                       int epochs = 100,
                       int batch_size = 32);

    // Learns fuzzy sets (if not provided), builds the NN, fuzzifies X_train, and trains
    void fit(const Matrix& X_train, const std::vector<double>& y_train);

    // Sequential: crisp data -> fuzzification -> neural network -> predictions
    Matrix predict(const Matrix& X);

    // Sequential prediction for a single sample
    double predictRow(const std::vector<double>& row);

    NeuralNetwork& network();
    const FuzzyModule& fuzzy() const;

private:
    std::vector<int> hidden_layers_;
    int output_size_;
    std::vector<std::string> activations_;
    double learning_rate_;
    int epochs_;
    int batch_size_;

    FuzzyModule fuzzy_;
    std::shared_ptr<NeuralNetwork> nn_;

    void buildFuzzyFromData(const Matrix& X);
    void buildNetwork();
};

// One-call general pipeline for main()
Matrix runHybridPipeline(const Matrix& X_train,
                         const std::vector<double>& y_train,
                         const Matrix& X_test,
                         const std::vector<int>& hidden_layers,
                         int output_size,
                         const std::vector<std::string>& activations,
                         const FuzzyModule& fuzzy = FuzzyModule(),
                         double learning_rate = 0.01,
                         int epochs = 100,
                         int batch_size = 32);

#endif