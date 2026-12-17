#include <iostream>
#include <cmath>
#include "data/data_loader.h"
#include "hybrid/fuzzy_module.h"

int main() {
    DataLoader loader;
    if (!loader.load("data/diabetes.csv")) return 1;
    loader.replaceZerosWithMedian({1, 2, 3, 4, 5});
    loader.split(0.70, 0.15, 42);

    FuzzyModule fm = FuzzyModule::diabetes();

    // fuzzify the RAW training data (not standardized)
    auto F = fm.transform(loader.XTrain());

    std::cout << "Fuzzy train shape: " << F.size() << " x " << F[0].size() << "\n";
    std::cout << "numInputs=" << fm.numInputs() << "  numOutputs=" << fm.numOutputs() << "\n\n";

    // row 0: raw values and its 24 fuzzy degrees
    std::cout << "Raw row 0: ";
    for (double v : loader.XTrain()[0]) std::cout << v << " ";
    std::cout << "\n";
    for (int k = 0; k < fm.numOutputs(); k++) {
        std::cout << fm.outputNames()[k] << " = " << F[0][k] << "\n";
    }

    // check: the 3 degrees of every feature must add up to 1 for every row
    double worst = 0;
    for (const auto& row : F) {
        for (int j = 0; j < fm.numInputs(); j++) {
            double s = row[3 * j] + row[3 * j + 1] + row[3 * j + 2];
            worst = std::max(worst, std::fabs(s - 1.0));
        }
    }
    std::cout << "\nLargest |sum - 1| over all rows and features: " << worst << "\n";
    return 0;
}
