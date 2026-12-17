#pragma once
#include <string>
#include <vector>

class DataLoader {
public:
    // Reads the CSV file. Returns false if the file can't be opened.
    bool load(const std::string& path);
 // Replaces 0 (meaning "missing") in the given columns with that column's median
    void replaceZerosWithMedian(const std::vector<int>& columns);

    // How many zeros are in a column (used to check the cleaning)
    int countZeros(int column) const;
        // Shuffles and splits into train / validation / test (test = the remainder)
    void split(double trainRatio, double valRatio, unsigned seed);

    const std::vector<std::vector<double>>& XTrain() const;
    const std::vector<double>& yTrain() const;
    const std::vector<std::vector<double>>& XVal() const;
    const std::vector<double>& yVal() const;
    const std::vector<std::vector<double>>& XTest() const;
    const std::vector<double>& yTest() const;

    // Computes mean and std of each feature from the TRAINING set only
    void fitScaler();

    // Applies (x - mean) / std to any data using the training mean and std
    std::vector<std::vector<double>> standardize(const std::vector<std::vector<double>>& X) const;
    int numSamples() const;
    int numFeatures() const;

    const std::vector<std::string>& featureNames() const;
    const std::vector<std::vector<double>>& X() const;  // features, one row per sample
    const std::vector<double>& y() const;               // labels (0 or 1)

private:
    std::vector<std::vector<double>> XTrain_, XVal_, XTest_;
    std::vector<double> yTrain_, yVal_, yTest_;
    std::vector<double> mean_, std_;
    std::vector<std::vector<double>> X_;
    std::vector<double> y_;
    std::vector<std::string> featureNames_;
};
