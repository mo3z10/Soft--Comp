#include <iostream>
#include <cmath>
#include "network.h"
#include "trainer.h"

int main() {
    // بيانات مسألة XOR
    Matrix X = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };
    Matrix y = {
        {0},
        {1},
        {1},
        {0}
    };

    // بناء الشبكة: 2 inputs -> 4 hidden (tanh) -> 1 output (sigmoid)
    Config cfg({2, 4, 1}, {"tanh", "sigmoid"}, 0.5, 5000, 4);
    cfg.loss = "mse";
    cfg.seed = 42;
    cfg.verbose = false;

    NeuralNetwork net(cfg);

    // 1. اختبار Gradient Checking قبل التدريب
    double grad_err = Trainer::gradient_check(net, X, y);
    std::cout << "1. Gradient Check max relative error: " << grad_err
              << (grad_err < 1e-5 ? " [PASS]" : " [CHECK!]") << "\n\n";

    // 2. التدريب على XOR
    cfg.verbose = true;
    net.config() = cfg;
    auto history = Trainer::fit(net, X, y);
    std::cout << "\nInitial Loss: " << history.front()
              << " | Final Loss: " << history.back() << "\n";

    // 3. التقييم والتوقعات
    EvaluationResult res = Trainer::evaluate(net, X, y);
    std::cout << "Evaluation: " << res.to_string() << "\n\n";

    Matrix preds = net.predict(X);
    std::cout << "XOR Predictions:\n";
    for (size_t i = 0; i < X.size(); ++i) {
        std::cout << X[i][0] << " XOR " << X[i][1]
                  << " = " << preds[i][0]
                  << " (expected " << y[i][0] << ")\n";
    }

    // 4. اختبار Save / Load والتأكد إن التوقعات متطابقة
    std::string model_path = "xor_model.txt";
    Trainer::save(net, model_path);
    NeuralNetwork loaded_net = Trainer::load(model_path);
    Matrix loaded_preds = loaded_net.predict(X);

    double max_diff = 0.0;
    for (size_t i = 0; i < preds.size(); ++i) {
        double d = std::abs(preds[i][0] - loaded_preds[i][0]);
        if (d > max_diff) max_diff = d;
    }
    std::cout << "\nSave/Load max prediction diff: " << max_diff
              << (max_diff < 1e-9 ? " [PASS]" : " [FAIL]") << "\n";

    return 0;
}
