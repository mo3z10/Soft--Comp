#include "hybrid/membership.h"

double trapezoid(double x, double a, double b, double c, double d) {
    if (x >= b && x <= c) return 1.0;                // top of the shape
    if (x > a && x < b) return (x - a) / (b - a);    // rising edge
    if (x > c && x < d) return (d - x) / (d - c);    // falling edge
    return 0.0;                                      // outside
}

double triangle(double x, double a, double b, double c) {
    return trapezoid(x, a, b, b, c);
}

double FuzzySet::degree(double x) const {
    return trapezoid(x, a, b, c, d);
}
