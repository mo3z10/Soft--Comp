#include "data/data_loader.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <numeric>
#include <cmath>


struct Dataset {
    std::vector<std::vector<double>> XTrain, XVal, XTest;
    std::vector<double> yTrain, yVal, yTest;
};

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
// Median of a list of numbers
static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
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
void DataLoader::replaceZerosWithMedian(const std::vector<int>& columns) {
    for (int col : columns) {
        // 1) collect the non-zero values of this column
        std::vector<double> valid;
        for (const auto& row : X_) {
            if (row[col] != 0.0) valid.push_back(row[col]);
        }

        // 2) their median
        double med = median(valid);

        // 3) replace every zero with it
        for (auto& row : X_) {
            if (row[col] == 0.0) row[col] = med;
        }
    }
}

int DataLoader::countZeros(int column) const {
    int count = 0;
    for (const auto& row : X_) {
        if (row[column] == 0.0) count++;
    }
    return count;
}
void DataLoader::split(double trainRatio, double valRatio, unsigned seed) {
    int n = numSamples();

    // 1) shuffled list of row indices 0..n-1
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);

    int nTrain = (int)(n * trainRatio);
    int nVal = (int)(n * valRatio);

    XTrain_.clear(); yTrain_.clear();
    XVal_.clear();   yVal_.clear();
    XTest_.clear();  yTest_.clear();

    // 2) first part -> train, next -> validation, rest -> test
    for (int i = 0; i < n; i++) {
        int k = idx[i];
        if (i < nTrain) {
            XTrain_.push_back(X_[k]); yTrain_.push_back(y_[k]);
        } else if (i < nTrain + nVal) {
            XVal_.push_back(X_[k]);   yVal_.push_back(y_[k]);
        } else {
            XTest_.push_back(X_[k]);  yTest_.push_back(y_[k]);
        }
    }
}

void DataLoader::fitScaler() {
    int f = numFeatures();
    mean_.assign(f, 0.0);
    std_.assign(f, 0.0);
    double n = (double)XTrain_.size();

    // mean of each column (training set only)
    for (const auto& row : XTrain_)
        for (int j = 0; j < f; j++) mean_[j] += row[j];
    for (int j = 0; j < f; j++) mean_[j] /= n;

    // standard deviation of each column
    for (const auto& row : XTrain_)
        for (int j = 0; j < f; j++) std_[j] += (row[j] - mean_[j]) * (row[j] - mean_[j]);
    for (int j = 0; j < f; j++) {
        std_[j] = std::sqrt(std_[j] / n);
        if (std_[j] == 0.0) std_[j] = 1.0;  // avoid dividing by zero
    }
}

std::vector<std::vector<double>> DataLoader::standardize(const std::vector<std::vector<double>>& X) const {
    std::vector<std::vector<double>> out = X;
    for (auto& row : out)
        for (size_t j = 0; j < row.size(); j++)
            row[j] = (row[j] - mean_[j]) / std_[j];
    return out;
}

Dataset getCleanData(std::string path) {
    DataLoader loader;

    loader.load(path);
    loader.replaceZerosWithMedian({1, 2, 3, 4, 5});
    loader.split(0.7, 0.15, 42);
    loader.fitScaler();

    Dataset data;
    data.XTrain = loader.standardize(loader.XTrain());
    data.XVal   = loader.standardize(loader.XVal());
    data.XTest  = loader.standardize(loader.XTest());

    data.yTrain = loader.yTrain();
    data.yVal   = loader.yVal();
    data.yTest  = loader.yTest();

    return data;
}

const std::vector<std::vector<double>>& DataLoader::XTrain() const { return XTrain_; }
const std::vector<double>& DataLoader::yTrain() const { return yTrain_; }
const std::vector<std::vector<double>>& DataLoader::XVal() const { return XVal_; }
const std::vector<double>& DataLoader::yVal() const { return yVal_; }
const std::vector<std::vector<double>>& DataLoader::XTest() const { return XTest_; }
const std::vector<double>& DataLoader::yTest() const { return yTest_; }
int DataLoader::numSamples() const { return (int)X_.size(); }
int DataLoader::numFeatures() const { return (int)featureNames_.size(); }
const std::vector<std::string>& DataLoader::featureNames() const { return featureNames_; }
const std::vector<std::vector<double>>& DataLoader::X() const { return X_; }
const std::vector<double>& DataLoader::y() const { return y_; }
