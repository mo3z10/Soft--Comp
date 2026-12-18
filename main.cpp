#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/data_loader.h"
#include "hybrid/hybrid_neuro_fuzzy.h"

namespace experiments_runner {
int runExperimentsPipeline();
} // namespace experiments_runner

namespace hybrid_tests {
int runHybridTests();
} // namespace hybrid_tests

namespace {

std::string trimCopy(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

bool parseCsvRow(const std::string& line, std::vector<double>& values) {
    values.clear();
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        std::string token = trimCopy(cell);
        if (token.empty()) continue;

        try {
            size_t idx = 0;
            double v = std::stod(token, &idx);
            if (idx != token.size()) return false;
            values.push_back(v);
        } catch (...) {
            return false;
        }
    }
    return !values.empty();
}

int runPredictFromFileInteractive() {
    std::string input_csv;
    std::string model_path;

    std::cout << "Enter CSV file path (e.g. data/diabetes.csv): ";
    std::getline(std::cin >> std::ws, input_csv);
    input_csv = trimCopy(input_csv);

    std::cout << "Enter model path [default: models/test_diabetes_hybrid.txt]: ";
    std::string line;
    std::getline(std::cin, line);
    model_path = trimCopy(line);
    if (model_path.empty()) {
        model_path = "models/test_diabetes_hybrid.txt";
    }

    std::ifstream in(input_csv);
    if (!in.is_open()) {
        std::cerr << "Error: could not open input file: " << input_csv << "\n";
        return 1;
    }

    hybrid_neuro_fuzzy model({16, 8}, 1, {"relu", "relu", "sigmoid"}, FuzzyModule::diabetes());
    if (!model.load(model_path)) {
        std::cerr << "Error: could not load saved model from: " << model_path << "\n";
        return 1;
    }

    Matrix rows;
    std::vector<int> row_numbers;
    int line_no = 0;

    while (std::getline(in, line)) {
        ++line_no;
        if (trimCopy(line).empty()) continue;

        std::vector<double> vals;
        if (!parseCsvRow(line, vals)) {
            if (line_no == 1 && rows.empty()) continue;
            std::cerr << "Warning: skipping malformed row " << line_no << "\n";
            continue;
        }

        if (vals.size() == 9) {
            vals.pop_back();
        }
        if (vals.size() != 8) {
            std::cerr << "Warning: skipping row " << line_no
                      << " (expected 8 features, got " << vals.size() << ")\n";
            continue;
        }

        rows.push_back(vals);
        row_numbers.push_back(line_no);
    }

    if (rows.empty()) {
        std::cerr << "Error: no valid 8-feature rows found in " << input_csv << "\n";
        return 1;
    }

    Matrix preds = model.predict(rows);
    std::cout << "\nPredictions from '" << input_csv << "' using '" << model_path << "':\n";
    std::cout << "  Line | Risk Probability | Class (>=0.5)\n";
    std::cout << "  -----+------------------+--------------\n";
    for (size_t i = 0; i < preds.size(); ++i) {
        double prob = preds[i].empty() ? 0.0 : preds[i][0];
        int cls = (prob >= 0.5) ? 1 : 0;
        std::cout << "  " << std::setw(4) << row_numbers[i] << " | "
                  << std::setw(16) << std::fixed << std::setprecision(4) << prob << " | "
                  << cls << "\n";
    }
    return 0;
}

int runInteractiveRowPredict() {
    std::string model_path;
    std::cout << "Enter model path [default: models/test_diabetes_hybrid.txt]: ";
    std::string line;
    std::getline(std::cin >> std::ws, line);
    model_path = trimCopy(line);
    if (model_path.empty()) {
        model_path = "models/test_diabetes_hybrid.txt";
    }

    hybrid_neuro_fuzzy model({16, 8}, 1, {"relu", "relu", "sigmoid"}, FuzzyModule::diabetes());
    if (!model.load(model_path)) {
        std::cerr << "Error: could not load saved model from: " << model_path << "\n";
        return 1;
    }

    const std::vector<std::string> feature_names = {
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    };

    std::vector<double> sample(8, 0.0);
    std::cout << "Enter 8 patient features:\n";
    for (size_t i = 0; i < feature_names.size(); ++i) {
        std::cout << "  " << feature_names[i] << ": ";
        if (!(std::cin >> sample[i])) {
            std::cerr << "Error: invalid numeric input.\n";
            return 1;
        }
    }

    double prob = model.predictRow(sample);
    int cls = (prob >= 0.5) ? 1 : 0;
    std::cout << "\nResult -> probability: " << std::fixed << std::setprecision(4) << prob
              << " | predicted class: " << cls << "\n";
    return 0;
}

int runByMode(const std::string& mode) {
    if (mode == "1" || mode == "--all") {
        int test_rc = hybrid_tests::runHybridTests();
        if (test_rc != 0) return test_rc;
        return experiments_runner::runExperimentsPipeline();
    }
    if (mode == "2" || mode == "--test") {
        return hybrid_tests::runHybridTests();
    }
    if (mode == "3" || mode == "--exp") {
        return experiments_runner::runExperimentsPipeline();
    }
    if (mode == "4" || mode == "--predict-file") {
        return runPredictFromFileInteractive();
    }
    if (mode == "5" || mode == "--predict-row") {
        return runInteractiveRowPredict();
    }

    std::cerr << "Unknown choice: " << mode << "\n";
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            return runByMode(argv[1]);
        }

        std::cout << "Select mode:\n"
                  << "  1. All (Tests + Experiments)\n"
                  << "  2. Tests only\n"
                  << "  3. Experiments only\n"
                  << "  4. Predict from CSV file\n"
                  << "  5. Predict single patient (interactive)\n"
                  << "Enter choice: ";

        std::string choice;
        if (!(std::cin >> choice)) {
            std::cerr << "Error: failed to read mode.\n";
            return 1;
        }

        return runByMode(choice);
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception: " << ex.what() << "\n";
        return 1;
    }
}