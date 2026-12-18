#ifndef TRAINER_H
#define TRAINER_H

#include "network.h"
#include "loss.h"
#include "metrics.h"
#include <string>
#include <vector>

class Trainer {
public:
    // تدريب الشبكة وإرجاع تاريخ الـ loss لكل epoch
    static std::vector<double> fit(NeuralNetwork& net, const Matrix& X, const Matrix& y);

    // تقييم الشبكة على بيانات اختبار
    static EvaluationResult evaluate(NeuralNetwork& net, const Matrix& X, const Matrix& y);

    // التحقق من صحة الـ Backpropagation مقارنة بـ Numerical Gradient
    static double gradient_check(NeuralNetwork& net, const Matrix& X, const Matrix& y, double eps = 1e-5);

    // حفظ وتحميل الموديل (architecture + hyperparameters + weights)
    static void save(const NeuralNetwork& net, const std::string& path);
    static NeuralNetwork load(const std::string& path);
};

#endif
