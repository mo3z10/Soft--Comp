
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
