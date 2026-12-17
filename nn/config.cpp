
#include "config.h"

#include <sstream>
#include <stdexcept>
 using namespace std;
Config::Config()
    : learning_rate(0.1),
      epochs(100),
      batch_size(32),
      loss("mse"),
      seed(42),
      verbose(false) {}

Config::Config(const vector<int>& sizes,
               const vector<string>& acts,
               double lr, int ep, int bs)
    : layer_sizes(sizes),
      activations(acts),
      learning_rate(lr),
      epochs(ep),
      batch_size(bs),
      loss("mse"),
      seed(42),
      verbose(false) {}

static bool is_known_activation(const string& a) {
    return a == "sigmoid" || a == "relu" || a == "tanh" ||
           a == "linear"  || a == "softmax";
}

void Config::validate() const {
    if (layer_sizes.size() < 2)
        throw invalid_argument("Config: need at least an input and an output layer");
    for (size_t i = 0; i < layer_sizes.size(); i++)
        if (layer_sizes[i] <= 0)
            throw invalid_argument("Config: layer sizes must be positive");

    if (activations.size() != layer_sizes.size() - 1)
        throw invalid_argument("Config: need one activation per layer after the input");
    for (size_t i = 0; i < activations.size(); i++)
        if (!is_known_activation(activations[i]))
            throw invalid_argument("Config: unknown activation '" + activations[i] + "'");

    if (loss != "mse" && loss != "cross_entropy")
        throw invalid_argument("Config: loss must be mse or cross_entropy");

    if (learning_rate <= 0.0) throw invalid_argument("Config: learning_rate must be > 0");
    if (epochs <= 0)          throw invalid_argument("Config: epochs must be > 0");
    if (batch_size <= 0)      throw invalid_argument("Config: batch_size must be > 0");
}

std::string Config::to_string() const {
    std::ostringstream s;
    s << "layer_sizes   : ";
    for (size_t i = 0; i < layer_sizes.size(); i++) s << layer_sizes[i] << " ";
    s << "\nactivations   : ";
    for (size_t i = 0; i < activations.size(); i++) s << activations[i] << " ";
    s << "\nloss          : " << loss
      << "\nlearning_rate : " << learning_rate
      << "\nepochs        : " << epochs
      << "\nbatch_size    : " << batch_size
      << "\nseed          : " << seed << "\n";
    return s.str();
}