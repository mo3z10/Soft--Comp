#include "data/data_loader.h"
#include <fstream>
#include <sstream>
#include <iostream>

// Splits "a,b,c" into {"a","b","c"}
static std::vector<std::string> splitLine(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        parts.push_back(item);
    }
    return parts;
}

bool DataLoader::load(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Cannot open file: " << path << "\n";
        return false;
    }

    X_.clear();
    y_.clear();
    featureNames_.clear();

    std::string line;

    // 1) Header line: all columns except the last are feature names
    std::getline(file, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::vector<std::string> header = splitLine(line);
    for (size_t i = 0; i + 1 < header.size(); i++) {
        featureNames_.push_back(header[i]);
    }

    // 2) Data lines: last column is the label
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();  // Windows line endings
        if (line.empty()) continue;

        std::vector<std::string> parts = splitLine(line);
        if (parts.size() != header.size()) continue;  // skip broken rows

        std::vector<double> row;
        for (size_t i = 0; i + 1 < parts.size(); i++) {
            row.push_back(std::stod(parts[i]));
        }
        X_.push_back(row);
        y_.push_back(std::stod(parts.back()));
    }

    return true;
}

int DataLoader::numSamples() const { return (int)X_.size(); }
int DataLoader::numFeatures() const { return (int)featureNames_.size(); }
const std::vector<std::string>& DataLoader::featureNames() const { return featureNames_; }
const std::vector<std::vector<double>>& DataLoader::X() const { return X_; }
const std::vector<double>& DataLoader::y() const { return y_; }
