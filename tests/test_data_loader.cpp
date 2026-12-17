#include <iostream>
#include "data/data_loader.h"

int main() {
    DataLoader loader;
    if (!loader.load("data/diabetes.csv")) return 1;

    std::cout << "Samples:  " << loader.numSamples() << "\n";
    std::cout << "Features: " << loader.numFeatures() << "\n";

    for (const auto& name : loader.featureNames()) std::cout << name << " ";
    std::cout << "\n";

    for (int i = 0; i < 3; i++) {
        for (double v : loader.X()[i]) std::cout << v << " ";
        std::cout << "| label = " << loader.y()[i] << "\n";
    }
    return 0;
}
