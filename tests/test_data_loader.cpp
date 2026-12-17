#include <iostream>
#include <cmath>
#include "data/data_loader.h"

// share of positive labels (to check the split keeps a similar balance)
static double positiveRate(const std::vector<double>& y) {
    double s = 0;
    for (double v : y) s += v;
    return s / y.size();
}

int main() {
    DataLoader loader;
    if (!loader.load("data/diabetes.csv")) return 1;

    loader.replaceZerosWithMedian({1, 2, 3, 4, 5});
    loader.split(0.70, 0.15, 42);
    loader.fitScaler();

    std::cout << "Train: " << loader.XTrain().size()
              << "  Val: " << loader.XVal().size()
              << "  Test: " << loader.XTest().size() << "\n";

    std::cout << "Positive rate  train: " << positiveRate(loader.yTrain())
              << "  val: " << positiveRate(loader.yVal())
              << "  test: " << positiveRate(loader.yTest()) << "\n";

    // check: standardized TRAIN set should have mean ~0 and std ~1
    auto Z = loader.standardize(loader.XTrain());
    for (int j = 0; j < loader.numFeatures(); j++) {
        double m = 0, s = 0;
        for (const auto& r : Z) m += r[j];
        m /= Z.size();
        for (const auto& r : Z) s += (r[j] - m) * (r[j] - m);
        s = std::sqrt(s / Z.size());
        std::cout << loader.featureNames()[j] << "  mean=" << m << "  std=" << s << "\n";
    }

    // raw row vs standardized row
    std::cout << "Raw row 0:          ";
    for (double v : loader.XTrain()[0]) std::cout << v << " ";
    std::cout << "\nStandardized row 0: ";
    for (double v : Z[0]) std::cout << v << " ";
    std::cout << "\n";
    return 0;
}
