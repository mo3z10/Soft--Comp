#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "data/data_loader.h"
#include "hybrid/hybrid_neuro_fuzzy.h"
#include "nn/network.h"
#include "nn/trainer.h"

namespace experiments_runner {
    namespace {

        Matrix toColumnMatrix(const std::vector<double>& y) {
            Matrix out;
            out.reserve(y.size());
            for (size_t i = 0; i < y.size(); ++i) {
                out.push_back(std::vector<double>(1, y[i]));
            }
            return out;
        }

        struct DatasetSplit {
            Matrix X_train;
            std::vector<double> y_train;
            Matrix X_val;
            std::vector<double> y_val;
            Matrix X_test;
            std::vector<double> y_test;
        };

        struct EvalMetrics {
            int tp = 0;
            int tn = 0;
            int fp = 0;
            int fn = 0;
            double accuracy = 0.0;
            double precision = 0.0;
            double recall = 0.0;
            double f1 = 0.0;
        };

        // Computes TP, TN, FP, FN and binary classification metrics at threshold 0.5
        EvalMetrics computeMetrics(const Matrix& preds, const std::vector<double>& y_true, double threshold = 0.5) {
            EvalMetrics m;
            for (size_t i = 0; i < preds.size() && i < y_true.size(); i++) {
                double prob = preds[i].empty() ? 0.0 : preds[i][0];
                int pred_cls = (prob >= threshold) ? 1 : 0;
                int true_cls = (y_true[i] >= 0.5) ? 1 : 0;

                if (pred_cls == 1 && true_cls == 1) m.tp++;
                else if (pred_cls == 0 && true_cls == 0) m.tn++;
                else if (pred_cls == 1 && true_cls == 0) m.fp++;
                else m.fn++;
            }

            int total = m.tp + m.tn + m.fp + m.fn;
            if (total > 0) {
                m.accuracy = static_cast<double>(m.tp + m.tn) / total;
            }
            if (m.tp + m.fp > 0) {
                m.precision = static_cast<double>(m.tp) / (m.tp + m.fp);
            }
            if (m.tp + m.fn > 0) {
                m.recall = static_cast<double>(m.tp) / (m.tp + m.fn);
            }
            if (m.precision + m.recall > 0.0) {
                m.f1 = 2.0 * m.precision * m.recall / (m.precision + m.recall);
            }
            return m;
        }

        void printMetricsRow(const std::string& name, const EvalMetrics& m) {
            std::cout << std::left << std::setw(28) << name
                      << std::fixed << std::setprecision(4)
                      << std::setw(10) << m.accuracy
                      << std::setw(10) << m.precision
                      << std::setw(10) << m.recall
                      << std::setw(10) << m.f1
                      << "TP=" << m.tp << " TN=" << m.tn << " FP=" << m.fp << " FN=" << m.fn << "\n";
        }

        void printSamplePredictions(const std::string& label, const Matrix& preds, const std::vector<double>& y_true, int count = 5) {
            std::cout << "\nSample predictions (" << label << "):\n";
            int limit = static_cast<int>(preds.size());
            if (count < limit) limit = count;

            for (int i = 0; i < limit; i++) {
                double prob = preds[i].empty() ? 0.0 : preds[i][0];
                int pred_cls = (prob >= 0.5) ? 1 : 0;
                std::cout << "  Sample " << i
                          << " | prob=" << std::fixed << std::setprecision(4) << prob
                          << " | pred=" << pred_cls
                          << " | actual=" << static_cast<int>(y_true[i]) << "\n";
            }
        }

        // Saves model comparison metrics to a CSV file inside experiments/
        bool saveMetricsCsv(const std::string& csv_path,
                            const EvalMetrics& baseline_m,
                            const EvalMetrics& hybrid_domain_m,
                            const EvalMetrics& hybrid_auto_m,
                            double lr,
                            int epochs,
                            int batch_size) {
            std::ofstream out(csv_path);
            if (!out.is_open()) {
                std::cerr << "Error: could not write metrics file to " << csv_path << "\n";
                return false;
            }

            out << "Model,LearningRate,Epochs,BatchSize,Accuracy,Precision,Recall,F1,TP,TN,FP,FN\n";
            out << std::fixed << std::setprecision(6);

            out << "Baseline_NN," << lr << "," << epochs << "," << batch_size << ","
                << baseline_m.accuracy << "," << baseline_m.precision << ","
                << baseline_m.recall << "," << baseline_m.f1 << ","
                << baseline_m.tp << "," << baseline_m.tn << ","
                << baseline_m.fp << "," << baseline_m.fn << "\n";

            out << "NeuroFuzzy_Domain," << lr << "," << epochs << "," << batch_size << ","
                << hybrid_domain_m.accuracy << "," << hybrid_domain_m.precision << ","
                << hybrid_domain_m.recall << "," << hybrid_domain_m.f1 << ","
                << hybrid_domain_m.tp << "," << hybrid_domain_m.tn << ","
                << hybrid_domain_m.fp << "," << hybrid_domain_m.fn << "\n";

            out << "NeuroFuzzy_Auto," << lr << "," << epochs << "," << batch_size << ","
                << hybrid_auto_m.accuracy << "," << hybrid_auto_m.precision << ","
                << hybrid_auto_m.recall << "," << hybrid_auto_m.f1 << ","
                << hybrid_auto_m.tp << "," << hybrid_auto_m.tn << ","
                << hybrid_auto_m.fp << "," << hybrid_auto_m.fn << "\n";

            out.close();
            return true;
        }

    } // namespace

    int runExperimentsPipeline() {
        DataLoader loader;
        if (!loader.load("data/diabetes.csv")) {
            std::cerr << "Failed to load data/diabetes.csv\n";
            return 1;
        }

        // Clean invalid zeros on diabetes features before splitting
        loader.replaceZerosWithMedian({1, 2, 3, 4, 5});

        // Split once with seed 42 so Baseline and Hybrid use the exact same samples
        loader.split(0.7, 0.15, 42);

        // 1) Raw cleaned data (good for Neuro-Fuzzy)
        DatasetSplit raw_data;
        raw_data.X_train = loader.XTrain();
        raw_data.y_train = loader.yTrain();
        raw_data.X_val   = loader.XVal();
        raw_data.y_val   = loader.yVal();
        raw_data.X_test  = loader.XTest();
        raw_data.y_test  = loader.yTest();

        // 2) Standardized data from the SAME split (good for Baseline NN)
        loader.fitScaler();
        DatasetSplit scaled_data;
        scaled_data.X_train = loader.standardize(loader.XTrain());
        scaled_data.y_train = loader.yTrain();
        scaled_data.X_val   = loader.standardize(loader.XVal());
        scaled_data.y_val   = loader.yVal();
        scaled_data.X_test  = loader.standardize(loader.XTest());
        scaled_data.y_test  = loader.yTest();

        std::cout << "Data ready -> Train: " << raw_data.X_train.size()
                  << ", Val: " << raw_data.X_val.size()
                  << ", Test: " << raw_data.X_test.size() << "\n";

        // Shared training hyperparameters for a fair comparison
        const std::vector<int> hidden_layers = {16, 8};
        const int output_size = 1;
        const std::vector<std::string> activations = {"relu", "relu", "sigmoid"};
        const double learning_rate = 0.01;
        const int epochs = 100;
        const int batch_size = 32;

        Matrix y_train_mat = toColumnMatrix(raw_data.y_train);
        Matrix y_val_mat   = toColumnMatrix(raw_data.y_val);
        Matrix y_test_mat  = toColumnMatrix(raw_data.y_test);

        // 1) Baseline NN on standardized data
        int num_features = scaled_data.X_train.empty() ? 0 : static_cast<int>(scaled_data.X_train[0].size());
        std::vector<int> baseline_layers = {num_features};
        for (int h : hidden_layers) baseline_layers.push_back(h);
        baseline_layers.push_back(output_size);

        NeuralNetwork baseline_nn(baseline_layers, activations, learning_rate, epochs, batch_size);
        (void)Trainer::fit(baseline_nn, scaled_data.X_train, y_train_mat);

        EvaluationResult baseline_val_eval = Trainer::evaluate(baseline_nn, scaled_data.X_val, y_val_mat);
        EvaluationResult baseline_test_eval = Trainer::evaluate(baseline_nn, scaled_data.X_test, y_test_mat);
        std::cout << "\n[Baseline NN Val]  " << baseline_val_eval.to_string() << "\n";
        std::cout << "[Baseline NN Test] " << baseline_test_eval.to_string() << "\n";

        Matrix baseline_preds = baseline_nn.predict(scaled_data.X_test);
        EvalMetrics baseline_metrics = computeMetrics(baseline_preds, scaled_data.y_test, 0.5);
        printSamplePredictions("Baseline NN (Test)", baseline_preds, scaled_data.y_test);

        // 2) Hybrid Neuro-Fuzzy with FuzzyModule::diabetes() on raw cleaned data
        FuzzyModule diabetes_fuzzy = FuzzyModule::diabetes();
        hybrid_neuro_fuzzy hybrid_domain(
            hidden_layers, output_size, activations, diabetes_fuzzy, learning_rate, epochs, batch_size
        );

        if (!hybrid_domain.fit(raw_data.X_train, raw_data.y_train)) {
            std::cerr << "Failed to fit hybrid_domain.\n";
            return 1;
        }

        std::cout << "\n[Neuro-Fuzzy Domain Val]\n";
        hybrid_domain.evaluate(raw_data.X_val, raw_data.y_val);
        std::cout << "[Neuro-Fuzzy Domain Test]\n";
        hybrid_domain.evaluate(raw_data.X_test, raw_data.y_test);

        Matrix hybrid_domain_preds = hybrid_domain.predict(raw_data.X_test);
        EvalMetrics hybrid_domain_metrics = computeMetrics(hybrid_domain_preds, raw_data.y_test, 0.5);
        printSamplePredictions("Neuro-Fuzzy Domain (Test)", hybrid_domain_preds, raw_data.y_test);

        // 3) Hybrid Neuro-Fuzzy with Auto-Built Fuzzy sets (generality check)
        hybrid_neuro_fuzzy hybrid_auto(
            hidden_layers, output_size, activations, FuzzyModule(), learning_rate, epochs, batch_size
        );

        if (!hybrid_auto.fit(raw_data.X_train, raw_data.y_train)) {
            std::cerr << "Failed to fit hybrid_auto.\n";
            return 1;
        }

        std::cout << "\n[Neuro-Fuzzy Auto Val]\n";
        hybrid_auto.evaluate(raw_data.X_val, raw_data.y_val);
        std::cout << "[Neuro-Fuzzy Auto Test]\n";
        hybrid_auto.evaluate(raw_data.X_test, raw_data.y_test);

        Matrix hybrid_auto_preds = hybrid_auto.predict(raw_data.X_test);
        EvalMetrics hybrid_auto_metrics = computeMetrics(hybrid_auto_preds, raw_data.y_test, 0.5);

        // 4) Side-by-side comparison table & save summary CSV
        std::cout << "\n=== Model Comparison (Test Set, Threshold = 0.5) ===\n";
        std::cout << std::left << std::setw(28) << "Model"
                  << std::setw(10) << "Accuracy"
                  << std::setw(10) << "Precision"
                  << std::setw(10) << "Recall"
                  << std::setw(10) << "F1-Score"
                  << "Confusion Counts\n";
        std::cout << "--------------------------------------------------------------------------------------------\n";
        printMetricsRow("Baseline NN (Scaled)", baseline_metrics);
        printMetricsRow("Neuro-Fuzzy Domain (Raw)", hybrid_domain_metrics);
        printMetricsRow("Neuro-Fuzzy Auto (Raw)", hybrid_auto_metrics);

        const std::string summary_path = "experiments/results_summary.csv";
        if (saveMetricsCsv(summary_path, baseline_metrics, hybrid_domain_metrics, hybrid_auto_metrics,
                           learning_rate, epochs, batch_size)) {
            std::cout << "\nSaved experiment summary to " << summary_path << "\n";
                           }

        // 5) Save / Load verification for trained Hybrid model
        const std::string saved_model_path = "experiments/hybrid_diabetes_model.txt";

        if (hybrid_domain.save(saved_model_path)) {
            hybrid_neuro_fuzzy reloaded_model(
                hidden_layers, output_size, activations, diabetes_fuzzy, learning_rate, epochs, batch_size
            );
            if (reloaded_model.load(saved_model_path)) {
                Matrix reloaded_preds = reloaded_model.predict(raw_data.X_test);
                double max_diff = 0.0;
                for (size_t i = 0; i < hybrid_domain_preds.size() && i < reloaded_preds.size(); i++) {
                    double diff = std::fabs(hybrid_domain_preds[i][0] - reloaded_preds[i][0]);
                    if (diff > max_diff) max_diff = diff;
                }
                std::cout << "Save/Load check -> max prediction diff: " << max_diff << "\n";
            }
        }

        return 0;
    }
}