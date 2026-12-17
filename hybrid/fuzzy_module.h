#pragma once
#include <string>
#include <vector>
#include "hybrid/membership.h"

class FuzzyModule {
public:
    // Builds the fuzzy design for the diabetes dataset (8 features x 3 sets)
    static FuzzyModule diabetes();

    // Adds one feature and its fuzzy sets
    void addFeature(const std::string& name, const std::vector<FuzzySet>& sets);

    // One row of crisp values -> fuzzy degrees (one value per set)
    std::vector<double> transformRow(const std::vector<double>& row) const;

    // Whole dataset: each row is fuzzified
    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const;

    int numInputs() const;    // number of crisp features
    int numOutputs() const;   // number of fuzzy features (total sets)
    const std::vector<std::string>& outputNames() const;  // e.g. "Glucose_Low"

private:
    std::vector<std::string> featureNames_;
    std::vector<std::vector<FuzzySet>> sets_;   // sets_[feature][set]
    std::vector<std::string> outputNames_;
};
