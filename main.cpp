#include <iostream>
#include <stdexcept>
#include <string>

namespace experiments_runner {
    int runExperimentsPipeline();
} // namespace experiments_runner

namespace hybrid_tests {
    int runHybridTests();
} // namespace hybrid_tests

namespace {

    void printUsage() {
        std::cout << "Usage: soft_comp [--exp | --test | --all]\n"
                  << "  --exp   Run full experiments & save results_summary.csv\n"
                  << "  --test  Run hybrid unit, diabetes, and edge-case tests\n"
                  << "  --all   Run tests then experiments (default)\n";
    }

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = (argc > 1) ? argv[1] : "--all";

        if (mode == "--help" || mode == "-h") {
            printUsage();
            return 0;
        }
        if (mode == "--exp") {
            return experiments_runner::runExperimentsPipeline();
        }
        if (mode == "--test") {
            return hybrid_tests::runHybridTests();
        }
        if (mode == "--all") {
            int test_rc = hybrid_tests::runHybridTests();
            if (test_rc != 0) return test_rc;
            return experiments_runner::runExperimentsPipeline();
        }

        std::cerr << "Unknown option: " << mode << "\n";
        printUsage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception: " << ex.what() << "\n";
        return 1;
    }
}