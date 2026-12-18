#ifndef TRAINER_H
#define TRAINER_H

#include "network.h"
#include "loss.h"
#include "metrics.h"
#include <string>
#include <vector>

class Trainer {
public:

    static std::vector<double> fit(NeuralNetwork& net, const Matrix& X, const Matrix& y);

    
    static EvaluationResult evaluate(NeuralNetwork& net, const Matrix& X, const Matrix& y);

    
    static double gradient_check(NeuralNetwork& net, const Matrix& X, const Matrix& y, double eps = 1e-5);

    static void save(const NeuralNetwork& net, const std::string& path);
    static NeuralNetwork load(const std::string& path);
};

#endif
