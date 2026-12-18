#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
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
    assert(!model.isFitted());

    bool ok = model.fit(X_train, y_train);
    assert(ok);
    assert(model.isFitted());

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
        assert(!std::isnan(preds[i][0]));
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    // Check single-row prediction matches batch prediction
    double single_pred = model.predictRow(X_test[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);

    // Check the one-call pipeline function (now returns HybridResult)
    HybridResult pipe_res = runHybridPipeline(
        X_train, y_train, X_test, {4}, 1, {"relu", "sigmoid"}
    );
    assert(pipe_res.success);
    assert(pipe_res.model.isFitted());
    assert(pipe_res.predictions.size() == X_test.size());
    assert(std::fabs(pipe_res.model.predictRow(X_test[0]) - pipe_res.predictions[0][0]) < 1e-9);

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
    bool ok = model.fit(loader.XTrain(), loader.yTrain());
    assert(ok);
    assert(model.isFitted());

    // Check fuzzy & NN dimensions match
    assert(model.fuzzy().numInputs() == 8);
    assert(model.fuzzy().numOutputs() == 24);
    assert(model.network().layers()[0].n_in() == 24);

    // Check predictions on the real RAW cleaned test split
    Matrix preds = model.predict(loader.XTest());
    assert(preds.size() == loader.XTest().size());
    for (size_t i = 0; i < preds.size(); i++) {
        assert(preds[i].size() == 1);
        assert(!std::isnan(preds[i][0]));
        assert(preds[i][0] >= 0.0 && preds[i][0] <= 1.0);
    }

    // Check single patient prediction
    double single_pred = model.predictRow(loader.XTest()[0]);
    assert(std::fabs(single_pred - preds[0][0]) < 1e-9);

    // Check save/load/evaluate interfaces (Member 2 TODO hooks)
    model.evaluate(loader.XTest(), loader.yTest());
    assert(model.save("models/test_diabetes_hybrid.txt"));

    hybrid_neuro_fuzzy loaded_model({16, 8}, 1, {"relu", "relu", "sigmoid"}, FuzzyModule::diabetes());
    assert(loaded_model.load("models/test_diabetes_hybrid.txt"));
    assert(loaded_model.isFitted());

    // TODO (Member 2): Uncomment after implementing real save/load to verify weights match:
    // assert(std::fabs(loaded_model.predictRow(loader.XTest()[0]) - preds[0][0]) < 1e-9);

    // Check the one-call pipeline function on diabetes data
    HybridResult pipe_res = runHybridPipeline(
        loader.XTrain(), loader.yTrain(), loader.XTest(),
        {16, 8}, 1, {"relu", "relu", "sigmoid"},
        FuzzyModule::diabetes()
    );
    assert(pipe_res.success);
    assert(pipe_res.model.isFitted());
    assert(pipe_res.predictions.size() == loader.XTest().size());

    std::cout << "[PASS] testHybridDiabetes\n";
}

// 3) Edge cases & error-handling tests
void testHybridEdgeCases() {
    // Unfitted model should fail safely
    hybrid_neuro_fuzzy unfitted({4}, 1, {"relu", "sigmoid"});
    assert(!unfitted.isFitted());
    assert(unfitted.predict({{1.0, 2.0}}).empty());
    assert(!unfitted.save("models/should_not_save.txt"));
    assert(!unfitted.load("models/missing_fuzzy.txt"));  // no FuzzyModule set

    bool threw = false;
    try {
        (void)unfitted.network();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Empty training data
    assert(!unfitted.fit({}, {}));

    // Mismatched X_train / y_train sizes
    Matrix X_small = {{1.0, 2.0}, {3.0, 4.0}};
    assert(!unfitted.fit(X_small, {0.0}));

    // Mismatched feature count with FuzzyModule::diabetes() (expects 8, given 2)
    hybrid_neuro_fuzzy mismatch_model({4}, 1, {"relu", "sigmoid"}, FuzzyModule::diabetes());
    assert(!mismatch_model.fit(X_small, {0.0, 1.0}));

    // Constant feature column (should not divide by zero or produce NaN)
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

    std::cout << "[PASS] testHybridEdgeCases\n";
}

int main() {
    testHybridGeneral();
    testHybridDiabetes();
    testHybridEdgeCases();
    std::cout << "All hybrid tests passed!\n";
    return 0;
}