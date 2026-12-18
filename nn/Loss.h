#ifndef SOFT__COMP_LOSS_H
#define SOFT__COMP_LOSS_H

#include "Activations.h" 
#include <memory>
#include <string>

using namespace std;

class Loss {
public:
    virtual ~Loss() {}

  
    virtual double compute(const Matrix& y_pred, const Matrix& y_true) const = 0;

    
    virtual Matrix derivative(const Matrix& y_pred, const Matrix& y_true) const = 0;

    virtual string name() const = 0;
};

class MSE : public Loss {
public:
    double compute(const Matrix& y_pred, const Matrix& y_true) const override;
    Matrix derivative(const Matrix& y_pred, const Matrix& y_true) const override;
    string name() const override { return "mse"; }
};

class CrossEntropy : public Loss {
public:
    double compute(const Matrix& y_pred, const Matrix& y_true) const override;
    Matrix derivative(const Matrix& y_pred, const Matrix& y_true) const override;
    string name() const override { return "cross_entropy"; }
};

shared_ptr<Loss> make_loss(const string& name);

#endif
