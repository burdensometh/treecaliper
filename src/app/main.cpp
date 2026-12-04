#include "treecaliper/caliper.hpp"
#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;

namespace {
void usage() {
  std::cerr << "usage:\n"
               "  treecaliper_cli inspect MODEL\n"
               "  treecaliper_cli score MODEL ROW...\n"
               "  treecaliper_cli explain MODEL ROW...\n"
               "  treecaliper_cli compare MODEL ROW...\n"
               "  treecaliper_cli bound [--budget N] [--threshold T] [--group G] MODEL ROW...\n";
}
std::string row_text(int argc, char** argv, int start) {
  std::ostringstream out; for (int i = start; i < argc; ++i) { if (i != start) out << ' '; out << argv[i]; } return out.str();
}

void print_extreme(const char* tag, const BoundExtreme& extreme) {
  std::cout << tag << ".value=" << std::setprecision(17) << extreme.value << '\n';
  std::cout << tag << ".exact=" << (extreme.exact ? "true" : "false") << '\n';
  std::cout << tag << ".witness_present=" << (extreme.has_witness ? "true" : "false") << '\n';
  if (extreme.witness) {
    const auto& witness = *extreme.witness;
    std::cout << tag << ".witness_verified=" << (witness.verified ? "true" : "false") << '\n';
    std::cout << tag << ".witness_score=" << std::setprecision(17) << witness.score << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) { usage(); return 2; }
  const std::string command = argv[1];
  int model_arg = 2;
  CaliperOptions caliper_options;
  if (command == "bound") {
    while (model_arg < argc) {
      const std::string flag = argv[model_arg];
      if (flag == "--budget" && model_arg + 1 < argc)
        caliper_options.budget = std::stoull(argv[++model_arg]);
      else if (flag == "--threshold" && model_arg + 1 < argc)
        caliper_options.class_threshold = std::stod(argv[++model_arg]);
      else if (flag == "--group" && model_arg + 1 < argc)
        caliper_options.group = argv[++model_arg];
      else
        break;
      ++model_arg;
    }
  }  if (model_arg >= argc) { usage(); return 2; }
  const auto source = load_model(argv[model_arg]);
  const auto compiled = Compiler{}.compile(source);
  if (command == "inspect") {
    std::cout << "revision=" << compiled.revision << " fingerprint=" << compiled.fingerprint
              << " dictionary_generation=" << compiled.dictionary_generation
              << " features=" << compiled.dictionary.entries().size() << " trees=" << compiled.trees.size() << '\n';
    return 0;
  }
  if (argc < model_arg + 2) { usage(); return 2; }
  if (command == "bound") {
    const auto partial = parse_partial_row(row_text(argc, argv, model_arg + 1),
                                           source.dictionary, "cli-row");
    const auto result = Caliper(compiled).analyze(partial, caliper_options);
    std::cout << "revision=" << result.revision << " fingerprint=" << result.fingerprint << '\n';
    std::cout << "base_score=" << std::setprecision(17) << result.base_score
              << " trees=" << result.tree_count << '\n';
    std::cout << "exact=" << (result.exact ? "true" : "false")
              << " cutoff=" << (result.cutoff ? "true" : "false")
              << " budget=" << result.budget
              << " nodes_visited=" << result.nodes_visited
              << " completions_visited=" << result.completions_visited << '\n';
    std::cout << "outer_low=" << std::setprecision(17) << result.outer_low
              << " outer_high=" << std::setprecision(17) << result.outer_high << '\n';
    print_extreme("low", result.low);
    print_extreme("high", result.high);
    if (result.low.witness)
      std::cout << "low.witness_row=" << render_witness(result.low.witness->row, source.dictionary) << '\n';
    if (result.high.witness)
      std::cout << "high.witness_row=" << render_witness(result.high.witness->row, source.dictionary) << '\n';
    const auto& classification = result.classification;
    std::cout << "classification.determined=" << (classification.determined ? "true" : "false")
              << " classification.label=" << classification.label
              << " classification.proof=" << to_string(classification.proof) << '\n';
    std::cout << "classification.observed_labels=";
    for (std::size_t i = 0; i < classification.observed_labels.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << classification.observed_labels[i];
    }
    std::cout << '\n';
    return 0;
  }
  const auto row = parse_row(row_text(argc, argv, model_arg + 1), source.dictionary, "cli-row");
  Predictor predictor(compiled);
  const auto prediction = predictor.predict(row);
  if (command == "score") {
    std::cout << std::setprecision(17) << prediction.score << '\n';
    for (const auto& tree : prediction.trees) std::cout << tree.tree << '\t' << tree.leaf_id << '\t' << tree.contribution << '\n';
  } else if (command == "explain") write_evidence(make_evidence(prediction), std::cout);
  else if (command == "compare") {
    const auto reference = ReferenceEvaluator(source).evaluate(row);
    const auto difference = compare_predictions(prediction, reference);
    std::cout << (difference.equal ? "MATCH" : "MISMATCH") << " delta=" << std::setprecision(17) << difference.score_delta << '\n';
    for (const auto& problem : difference.problems) std::cout << problem << '\n';
    return difference.equal ? 0 : 1;
  } else { usage(); return 2; }
  return 0;
} catch (const std::exception& error) {
  std::cerr << "treecaliper: " << error.what() << '\n'; return 1;
}

