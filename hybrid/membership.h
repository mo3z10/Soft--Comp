#pragma once
#include <string>

// Trapezoid membership function with points a <= b <= c <= d.
// A triangle is a trapezoid with b == c.
double trapezoid(double x, double a, double b, double c, double d);

// Triangle membership function with points a <= b <= c.
double triangle(double x, double a, double b, double c);

// A named fuzzy set, e.g. "Low" for Glucose
struct FuzzySet {
    std::string name;
    double a, b, c, d;

    // degree of membership of x in this set (0 to 1)
    double degree(double x) const;
};
