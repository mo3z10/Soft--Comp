
#include "layer.h"

#include <stdexcept>

Layer::Layer(int n_in, int n_out, const string& activation, mt19937& rng)
    : n_in_(n_in), n_out_(n_out), activation_(make_activation(activation)) {


    if (n_in <= 0 || n_out <= 0)
        throw invalid_argument("Layer: sizes must be positive");

    uniform_real_distribution<double> dist(-0.5, 0.5);
    weights = Matrix(n_in + 1, vector<double>(n_out, 0.0));

    for (int i = 0; i <= n_in; i++)
        for (int j = 0; j < n_out; j++)
            weights[i][j] = dist(rng);

    grad_weights = Matrix(n_in + 1, vector<double>(n_out, 0.0));
}

Matrix Layer::forward(const Matrix& X) {
    if (!X.empty() && (int)X[0].size() != n_in_)
        throw invalid_argument("Layer::forward: input has wrong number of features");

    int batch = X.size();

    Matrix Xb(batch, vector<double>(n_in_ + 1, 1.0));

    for (int s = 0; s < batch; s++)
        for (int i = 0; i < n_in_; i++)
            Xb[s][i + 1] = X[s][i];

    Matrix z(batch, vector<double>(n_out_, 0.0));

    for (int s = 0; s < batch; s++)
        for (int j = 0; j < n_out_; j++) {
            double sum = 0.0;

            for (int i = 0; i <= n_in_; i++)
                sum += Xb[s][i] * weights[i][j];

            z[s][j] = sum;
        }

    last_input_ = Xb;
    last_z_ = z;

    return activation_->forward(z);
}
//Member 2
Matrix Layer::backward(const Matrix& grad_out) {
    if (last_input_.empty() || last_z_.empty()) {
        throw runtime_error("Layer::backward called before forward.");
    }

    size_t batch_size = last_z_.size();
    size_t out_dim = last_z_[0].size();
    size_t in_rows = weights.size();       
    size_t in_cols = last_input_[0].size(); 

    Matrix grad_z = activation_->backward(last_z_, grad_out);

    
    grad_weights.assign(in_rows, vector<double>(out_dim, 0.0));
    for (size_t i = 0; i < in_cols; ++i) {
        for (size_t k = 0; k < batch_size; ++k) {
            double x_val = last_input_[k][i];
            for (size_t j = 0; j < out_dim; ++j) {
                grad_weights[i][j] += x_val * grad_z[k][j];
            }
        }
    }

    
    Matrix grad_in(batch_size, vector<double>(n_in_, 0.0));
    for (size_t k = 0; k < batch_size; ++k) {
        for (size_t i = 0; i < static_cast<size_t>(n_in_); ++i) {
            double sum = 0.0;
            for (size_t j = 0; j < out_dim; ++j) {
                //sum += grad_z[k][j] * weights[i][j];
                sum += grad_z[k][j] * weights[i + 1][j];
            }
            grad_in[k][i] = sum;
        }
    }

    return grad_in;
}

void Layer::update(double learning_rate) {
    if (grad_weights.empty()) {
        throw runtime_error("Layer::update called before backward.");
    }

    for (size_t i = 0; i < weights.size(); ++i) {
        for (size_t j = 0; j < weights[i].size(); ++j) {
            weights[i][j] -= learning_rate * grad_weights[i][j];
        }
    }
}
