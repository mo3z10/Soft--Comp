#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "../data/data_loader.h"
#include "../hybrid/hybrid_neuro_fuzzy.h"
// 1) General test: works on ANY dataset (2 features here, auto-built fuzzy sets)
void testHybridGeneral() {
    Matrix X_train = {
        {1.0, 10.0},
        {2.0, 20.0},
        {3.0, 30.0},
        {4.0, 40.0}
    };
    std::vector<double> y_train = {0, 0, 1, 1};

    Matrix X_test = {
        {1.5, 15.0},
        {3.5, 35.0}
    };

    // Build without passing a FuzzyModule -> auto-builds 3 fuzzy sets per feature
    hybrid_neuro_fuzzy model({4}, 1, {"relu", "sigmoid"});
    model.fit(X_train, y_train);

    // Check auto-discovered fuzzy dimensions (2 inputs -> 2 * 3 = 6 fuzzy outputs)
    assert(model.fuzzy().numInputs() == 2);
    assert(model.fuzzy().numOutputs() == 6);

    // Check NN input layer matches fuzzy outputs
    assert(model.network().layers()[0].n_in() == 6);

    // Check sequential predictions shape and probability range [0, 1]
    Matrix preds = model.predict(X_test);
    assert(preds.size() == X_test.size());
    for (size_t i = 0; i < preds.size(); i++) {
        assert(preds[i].size() == 1);
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    // Check single-row prediction matches batch prediction
    double single_pred = model.predictRow(X_test[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);

    // Check the one-call pipeline function
    Matrix pipe_preds = runHybridPipeline(
        X_train, y_train, X_test, {4}, 1, {"relu", "sigmoid"}
    );
    assert(pipe_preds.size() == X_test.size());

    std::cout << "[PASS] testHybridGeneral\n";
}

// 2) Problem-specific test: diabetes.csv + DataLoader + FuzzyModule::diabetes()
void testHybridDiabetes() {
    DataLoader loader;
    bool loaded = loader.load("data/diabetes.csv");
    assert(loaded);

    loader.replaceZerosWithMedian({1, 2, 3, 4, 5});
    loader.split(0.7, 0.15, 42);

    // Build with Member 3's domain fuzzy sets for diabetes (8 features -> 24 fuzzy sets)
    FuzzyModule fuzzy = FuzzyModule::diabetes();
    hybrid_neuro_fuzzy model({16, 8}, 1, {"relu", "relu", "sigmoid"}, fuzzy);
    model.fit(loader.XTrain(), loader.yTrain());

    // Check fuzzy & NN dimensions match
    assert(model.fuzzy().numInputs() == 8);
    assert(model.fuzzy().numOutputs() == 24);
    assert(model.network().layers()[0].n_in() == 24);

    // Check predictions on the real test split
    Matrix preds = model.predict(loader.XTest());
    assert(preds.size() == loader.XTest().size());
    for (size_t i = 0; i < preds.size(); i++) {
        assert(preds[i].size() == 1);
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    // Check single patient prediction
    double single_pred = model.predictRow(loader.XTest()[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);

    // Check the one-call pipeline function on diabetes data
    Matrix pipe_preds = runHybridPipeline(
        loader.XTrain(), loader.yTrain(), loader.XTest(),
        {16, 8}, 1, {"relu", "relu", "sigmoid"},
        FuzzyModule::diabetes()
    );
    assert(pipe_preds.size() == loader.XTest().size());

    std::cout << "[PASS] testHybridDiabetes\n";
}

int main() {
    testHybridGeneral();
    testHybridDiabetes();
    return 0;
}