#ifndef HYBRID_NEURO_FUZZY_H
#define HYBRID_NEURO_FUZZY_H

#include <memory>
#include <string>
#include <vector>
#include "hybrid/fuzzy_module.h"
#include "nn/network.h"

using Matrix = std::vector<std::vector<double>>;

class hybrid_neuro_fuzzy {
public:
    hybrid_neuro_fuzzy() = default;

    hybrid_neuro_fuzzy(const std::vector<int>& hidden_layers,
                       int output_size,
                       const std::vector<std::string>& activations,
                       const FuzzyModule& fuzzy = FuzzyModule(),
                       double learning_rate = 0.01,
                       int epochs = 100,
                       int batch_size = 32);

    bool fit(const Matrix& X_train, const std::vector<double>& y_train);
    Matrix predict(const Matrix& X) const;
    double predictRow(const std::vector<double>& row) const;

    void evaluate(const Matrix& X_test, const std::vector<double>& y_test) const;
    bool save(const std::string& model_path) const;
    bool load(const std::string& model_path);

    bool isFitted() const;
    NeuralNetwork& network();
    const FuzzyModule& fuzzy() const;

private:
    std::vector<int> hidden_layers_;
    int output_size_ = 1;
    std::vector<std::string> activations_;
    double learning_rate_ = 0.01;
    int epochs_ = 100;
    int batch_size_ = 32;

    FuzzyModule fuzzy_;
    std::shared_ptr<NeuralNetwork> nn_;

    void buildFuzzyFromData(const Matrix& X);
    void buildNetwork();
};

struct HybridResult {
    hybrid_neuro_fuzzy model;
    Matrix predictions;
    bool success = false;
};

HybridResult runHybridPipeline(const Matrix& X_train,
                               const std::vector<double>& y_train,
                               const Matrix& X_test,
                               const std::vector<int>& hidden_layers,
                               int output_size,
                               const std::vector<std::string>& activations,
                               const FuzzyModule& fuzzy = FuzzyModule(),
                               double learning_rate = 0.01,
                               int epochs = 100,
                               int batch_size = 32);

#endif // HYBRID_NEURO_FUZZY_H