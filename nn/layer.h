
#ifndef LAYER_H
#define LAYER_H

#include <memory>
#include <random>
#include <string>
#include <vector>

#include "activations.h"
using namespace std;
class Layer {
public:

    Matrix weights;

    Matrix grad_weights;



    Layer(int n_in, int n_out, const std::string& activation, std::mt19937& rng);


    Matrix forward(const Matrix& X);

    Matrix backward(const Matrix& grad_out);

    void update(double learning_rate);

    int n_in() const { return n_in_; }
    int n_out() const { return n_out_; }
    std::string activation_name() const { return activation_->name(); }

private:
    int n_in_, n_out_;
    std::shared_ptr<Activation> activation_;

    Matrix last_input_;
    Matrix last_z_;
};

#endif