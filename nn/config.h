
#ifndef CONFIG_H
#define CONFIG_H

#include <string>
#include <vector>

using namespace std;

class Config {
public:

    vector<int> layer_sizes;
    vector<string> activations;

    double learning_rate;
    int epochs;
    int batch_size;
    string loss;
    unsigned int seed;
    bool verbose;

    Config();

    Config(const vector<int>& sizes,
           const vector<string>& acts,
           double lr, int epochs, int batch_size);

    void validate() const;

    string to_string() const;
};

#endif
