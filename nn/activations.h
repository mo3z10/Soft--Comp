#ifndef SOFT__COMP_ACTIVATIONS_H
#define SOFT__COMP_ACTIVATIONS_H
 using namespace std;
#include <memory>
#include <string>
#include <vector>


typedef vector<vector<double> > Matrix;

class Activation {
public:
    virtual ~Activation() {}

    virtual Matrix forward(const Matrix& z) const = 0;

    virtual Matrix derivative(const Matrix& z) const = 0;


    virtual Matrix backward(const Matrix& z, const Matrix& grad_out) const;

    virtual std::string name() const = 0;
};

class Sigmoid : public Activation {
public:
    Matrix forward(const Matrix& z) const;
    Matrix derivative(const Matrix& z) const;
    string name() const { return "sigmoid"; }
};

class ReLU : public Activation {
public:
    Matrix forward(const Matrix& z) const;
    Matrix derivative(const Matrix& z) const;
    string name() const { return "relu"; }
};

class Tanh : public Activation {
public:
    Matrix forward(const Matrix& z) const;
    Matrix derivative(const Matrix& z) const;
    string name() const { return "tanh"; }
};

class Linear : public Activation {
public:
    Matrix forward(const Matrix& z) const;
    Matrix derivative(const Matrix& z) const;
    string name() const { return "linear"; }
};

class Softmax : public Activation {
public:
    Matrix forward(const Matrix& z) const;

    Matrix derivative(const Matrix& z) const;

    Matrix backward(const Matrix& z, const Matrix& grad_out) const;
    std::string name() const { return "softmax"; }
};


shared_ptr<Activation> make_activation(const std::string& name);

#endif

