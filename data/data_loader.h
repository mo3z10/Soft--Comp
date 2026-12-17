#pragma once
#include <string>
#include <vector>

class DataLoader {
public:
    // Reads the CSV file. Returns false if the file can't be opened.
    bool load(const std::string& path);

    int numSamples() const;
    int numFeatures() const;

    const std::vector<std::string>& featureNames() const;
    const std::vector<std::vector<double>>& X() const;  // features, one row per sample
    const std::vector<double>& y() const;               // labels (0 or 1)

private:
    std::vector<std::vector<double>> X_;
    std::vector<double> y_;
    std::vector<std::string> featureNames_;
};
