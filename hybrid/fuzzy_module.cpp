#include "hybrid/fuzzy_module.h"

void FuzzyModule::addFeature(const std::string& name, const std::vector<FuzzySet>& sets) {
    featureNames_.push_back(name);
    sets_.push_back(sets);
    for (const auto& s : sets) {
        outputNames_.push_back(name + "_" + s.name);
    }
}

std::vector<double> FuzzyModule::transformRow(const std::vector<double>& row) const {
    std::vector<double> out;
    for (size_t j = 0; j < sets_.size(); j++) {
        for (const auto& s : sets_[j]) {
            out.push_back(s.degree(row[j]));
        }
    }
    return out;
}

std::vector<std::vector<double>> FuzzyModule::transform(const std::vector<std::vector<double>>& X) const {
    std::vector<std::vector<double>> out;
    for (const auto& row : X) {
        out.push_back(transformRow(row));
    }
    return out;
}

int FuzzyModule::numInputs() const { return (int)sets_.size(); }
int FuzzyModule::numOutputs() const { return (int)outputNames_.size(); }
const std::vector<std::string>& FuzzyModule::outputNames() const { return outputNames_; }

FuzzyModule FuzzyModule::diabetes() {
    const double NEG = -1e9, POS = 1e9;
    FuzzyModule fm;

    // Same feature order as the CSV columns. Each set: {name, a, b, c, d}
    fm.addFeature("Pregnancies", {
        {"Low", NEG, NEG, 1, 3}, {"Medium", 1, 3, 5, 7}, {"High", 5, 7, POS, POS}});
    fm.addFeature("Glucose", {
        {"Low", NEG, NEG, 90, 105}, {"Medium", 90, 105, 120, 135}, {"High", 120, 135, POS, POS}});
    fm.addFeature("BloodPressure", {
        {"Low", NEG, NEG, 72, 82}, {"Medium", 72, 82, 88, 96}, {"High", 88, 96, POS, POS}});
    fm.addFeature("SkinThickness", {
        {"Low", NEG, NEG, 18, 24}, {"Medium", 18, 24, 30, 36}, {"High", 30, 36, POS, POS}});
    fm.addFeature("Insulin", {
        {"Low", NEG, NEG, 60, 100}, {"Medium", 60, 100, 140, 180}, {"High", 140, 180, POS, POS}});
    fm.addFeature("BMI", {
        {"Low", NEG, NEG, 22, 26}, {"Medium", 22, 26, 29, 32}, {"High", 29, 32, POS, POS}});
    fm.addFeature("DiabetesPedigreeFunction", {
        {"Low", NEG, NEG, 0.25, 0.45}, {"Medium", 0.25, 0.45, 0.65, 0.85}, {"High", 0.65, 0.85, POS, POS}});
    fm.addFeature("Age", {
        {"Low", NEG, NEG, 25, 32}, {"Medium", 25, 32, 42, 48}, {"High", 42, 48, POS, POS}});

    return fm;
}
