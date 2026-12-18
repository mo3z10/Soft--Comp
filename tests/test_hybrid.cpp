#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/data_loader.h"
#include "hybrid/hybrid_neuro_fuzzy.h"

namespace hybrid_tests {

namespace {

void printSectionHeader(const std::string& title) {
    std::cout << "\n============================================================\n";
    std::cout << "  " << title << "\n";
    std::cout << "============================================================\n";
}

void printPredictionsTable(const std::string& label, const Matrix& preds, size_t max_rows = 5) {
    std::cout << "[" << label << "] Sample Predictions (showing up to " << max_rows << " rows):\n";
    std::cout << "  Row | Predicted Probability (Class 1 Risk) | Predicted Class (>=0.5)\n";
    std::cout << "  ----+--------------------------------------+--------------------------\n";

    size_t limit = preds.size() < max_rows ? preds.size() : max_rows;
    for (size_t i = 0; i < limit; ++i) {
        double prob = preds[i][0];
        int cls = (prob >= 0.5) ? 1 : 0;
        std::cout << "  " << std::setw(3) << i << " | "
                  << std::setw(36) << std::fixed << std::setprecision(6) << prob << " | "
                  << cls << "\n";
    }
}

void printPersistenceCheck(const std::string& path, double before_prob, double after_prob) {
    double diff = std::fabs(before_prob - after_prob);
    std::cout << "[Persistence Check] File: " << path << "\n"
              << "  - Before save (Sample 0 prob) : " << std::fixed << std::setprecision(8) << before_prob << "\n"
              << "  - After load  (Sample 0 prob) : " << std::fixed << std::setprecision(8) << after_prob << "\n"
              << "  - Absolute diff               : " << std::scientific << std::setprecision(3) << diff
              << std::defaultfloat << "\n";
}

// 1) General test: works on ANY dataset (2 features here, auto-built fuzzy sets)
void testHybridGeneral() {
    printSectionHeader("Test 1: testHybridGeneral (Auto Fuzzy Sets)");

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

    hybrid_neuro_fuzzy model({4}, 1, {"relu", "sigmoid"});
    assert(!model.isFitted());

    bool ok = model.fit(X_train, y_train);
    assert(ok);
    assert(model.isFitted());

    assert(model.fuzzy().numInputs() == 2);
    assert(model.fuzzy().numOutputs() == 6);
    assert(model.network().layers()[0].n_in() == 6);

    std::cout << "  - Features: " << X_train[0].size()
              << " | Fuzzy outputs (3 sets/feat): " << model.fuzzy().numOutputs()
              << " | NN input layer: " << model.network().layers()[0].n_in() << "\n";

    Matrix preds = model.predict(X_test);
    assert(preds.size() == X_test.size());
    for (size_t i = 0; i < preds.size(); i++) {
        assert(preds[i].size() == 1);
        assert(!std::isnan(preds[i][0]));
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    double single_pred = model.predictRow(X_test[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);
    printPredictionsTable("General Model", preds, X_test.size());

    HybridResult pipe_res = runHybridPipeline(
        X_train, y_train, X_test, {4}, 1, {"relu", "sigmoid"}
    );
    assert(pipe_res.success);
    assert(pipe_res.model.isFitted());
    assert(pipe_res.predictions.size() == X_test.size());
    assert(std::fabs(pipe_res.model.predictRow(X_test[0]) - pipe_res.predictions[0][0]) < 1e-9);
    printPredictionsTable("General Pipeline", pipe_res.predictions, X_test.size());

    std::cout << "[PASS] testHybridGeneral\n";
}

// 2) Problem-specific test: diabetes.csv + DataLoader + FuzzyModule::diabetes()
void testHybridDiabetes() {
    printSectionHeader("Test 2: testHybridDiabetes (Domain Fuzzy Sets)");

    DataLoader loader;
    bool loaded = loader.load("data/diabetes.csv");
    assert(loaded);

    loader.replaceZerosWithMedian({1, 2, 3, 4, 5});
    loader.split(0.7, 0.15, 42);

    std::cout << "  - Split sizes -> Train: " << loader.XTrain().size()
              << " | Test: " << loader.XTest().size() << "\n";

    FuzzyModule fuzzy = FuzzyModule::diabetes();
    hybrid_neuro_fuzzy model({16, 8}, 1, {"relu", "relu", "sigmoid"}, fuzzy);
    bool ok = model.fit(loader.XTrain(), loader.yTrain());
    assert(ok);
    assert(model.isFitted());

    assert(model.fuzzy().numInputs() == 8);
    assert(model.fuzzy().numOutputs() == 24);
    assert(model.network().layers()[0].n_in() == 24);

    Matrix preds = model.predict(loader.XTest());
    assert(preds.size() == loader.XTest().size());
    for (size_t i = 0; i < preds.size(); i++) {
        assert(preds[i].size() == 1);
        assert(!std::isnan(preds[i][0]));
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    double single_pred = model.predictRow(loader.XTest()[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);
    printPredictionsTable("Diabetes Model", preds, 5);

    std::cout << "[Evaluation Metrics on Test Set]\n  ";
    model.evaluate(loader.XTest(), loader.yTest());

    const std::string model_path = "models/test_diabetes_hybrid.txt";
    assert(model.save(model_path));

    hybrid_neuro_fuzzy loaded_model({16, 8}, 1, {"relu", "relu", "sigmoid"}, FuzzyModule::diabetes());
    assert(loaded_model.load(model_path));
    assert(loaded_model.isFitted());

    double reloaded_pred = loaded_model.predictRow(loader.XTest()[0]);
    printPersistenceCheck(model_path, preds[0][0], reloaded_pred);
    assert(std::fabs(reloaded_pred - preds[0][0]) < 1e-7);

    HybridResult pipe_res = runHybridPipeline(
        loader.XTrain(), loader.yTrain(), loader.XTest(),
        {16, 8}, 1, {"relu", "relu", "sigmoid"},
        FuzzyModule::diabetes()
    );
    assert(pipe_res.success);
    assert(pipe_res.model.isFitted());
    assert(pipe_res.predictions.size() == loader.XTest().size());
    printPredictionsTable("Diabetes Pipeline", pipe_res.predictions, 5);

    std::cout << "[PASS] testHybridDiabetes\n";
}

// 3) Edge cases & error-handling tests
void testHybridEdgeCases() {
    printSectionHeader("Test 3: testHybridEdgeCases (Expected Guard Errors)");

    hybrid_neuro_fuzzy unfitted({4}, 1, {"relu", "sigmoid"});
    assert(!unfitted.isFitted());
    std::cout << "  [Expected Guard] predict() before fit/load -> ";
    assert(unfitted.predict({{1.0, 2.0}}).empty());

    std::cout << "  [Expected Guard] save() on unfitted model -> ";
    assert(!unfitted.save("models/should_not_save.txt"));

    std::cout << "  [Expected Guard] load() without FuzzyModule -> ";
    assert(!unfitted.load("models/missing_fuzzy.txt"));

    bool threw = false;
    try {
        (void)unfitted.network();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    std::cout << "  [Expected Guard] network() on unfitted model threw std::runtime_error (OK)\n";

    std::cout << "  [Expected Guard] fit() with empty data -> ";
    assert(!unfitted.fit({}, {}));

    Matrix X_small = {{1.0, 2.0}, {3.0, 4.0}};
    std::cout << "  [Expected Guard] fit() with X/y size mismatch -> ";
    assert(!unfitted.fit(X_small, {0.0}));

    hybrid_neuro_fuzzy mismatch_model({4}, 1, {"relu", "sigmoid"}, FuzzyModule::diabetes());
    std::cout << "  [Expected Guard] fit() with FuzzyModule feature mismatch -> ";
    assert(!mismatch_model.fit(X_small, {0.0, 1.0}));

    Matrix X_const = {
        {5.0, 1.0},
        {5.0, 2.0},
        {5.0, 3.0},
        {5.0, 4.0}
    };
    hybrid_neuro_fuzzy const_model({4}, 1, {"relu", "sigmoid"});
    assert(const_model.fit(X_const, {0.0, 0.0, 1.0, 1.0}));
    Matrix const_preds = const_model.predict({{5.0, 2.5}});
    assert(const_preds.size() == 1 && !std::isnan(const_preds[0][0]));
    printPredictionsTable("Constant Column Guard", const_preds, 1);

    std::cout << "[PASS] testHybridEdgeCases\n";
}

} // namespace

int runHybridTests() {
    testHybridGeneral();
    testHybridDiabetes();
    testHybridEdgeCases();
    std::cout << "\nAll hybrid tests passed!\n";
    return 0;
}

} // namespace hybrid_tests