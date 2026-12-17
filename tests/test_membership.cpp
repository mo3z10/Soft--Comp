#include <iostream>
#include <vector>
#include "hybrid/membership.h"

int main() {
    const double NEG = -1e9, POS = 1e9;

    // Example design for Glucose (mg/dL)
    std::vector<FuzzySet> glucose = {
        {"Low",    NEG, NEG,  90, 110},
        {"Medium",  90, 110, 125, 145},
        {"High",   125, 145, POS, POS}
    };

    double tests[] = {70, 90, 100, 110, 118, 135, 145, 180};
    for (double g : tests) {
        std::cout << "Glucose " << g << ":  ";
        double sum = 0;
        for (const auto& s : glucose) {
            double d = s.degree(g);
            sum += d;
            std::cout << s.name << "=" << d << "  ";
        }
        std::cout << "(sum=" << sum << ")\n";
    }
    return 0;
}
