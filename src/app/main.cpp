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
  std::cerr << "usage:\n  treecaliper_cli inspect MODEL\n  treecaliper_cli score MODEL ROW...\n  treecaliper_cli explain MODEL ROW...\n  treecaliper_cli compare MODEL ROW...\n";
}
std::string row_text(int argc, char** argv, int start) {
  std::ostringstream out; for (int i = start; i < argc; ++i) { if (i != start) out << ' '; out << argv[i]; } return out.str();
}
}

int main(int argc, char** argv) try {
  if (argc < 3) { usage(); return 2; }
  const std::string command = argv[1];
  const auto source = load_model(argv[2]);
  const auto compiled = Compiler{}.compile(source);
  if (command == "inspect") {
    std::cout << "revision=" << compiled.revision << " fingerprint=" << compiled.fingerprint
              << " dictionary_generation=" << compiled.dictionary_generation
              << " features=" << compiled.dictionary.entries().size() << " trees=" << compiled.trees.size()
              << " dimensions=" << compiled.dimensions();
    if (!compiled.targets.empty()) {
      std::cout << " targets=";
      for (std::size_t i = 0; i < compiled.targets.size(); ++i) { if (i) std::cout << ','; std::cout << compiled.targets[i]; }
    }
    std::cout << '\n';
    return 0;
  }
  if (argc < 4) { usage(); return 2; }
  const auto row = parse_row(row_text(argc, argv, 3), source.dictionary, "cli-row");
  Predictor predictor(compiled);
  const auto prediction = predictor.predict(row);
  if (command == "score") {
    if (prediction.scalar()) {
      std::cout << std::setprecision(17) << prediction.score() << '\n';
      for (const auto& tree : prediction.trees)
        std::cout << tree.tree << '\t' << tree.leaf_id << '\t' << tree.contributions.front() << '\n';
    } else {
      std::cout << std::setprecision(17);
      for (std::size_t dimension = 0; dimension < prediction.scores.size(); ++dimension)
        std::cout << prediction.targets[dimension] << '\t' << prediction.scores[dimension] << '\n';
      for (const auto& tree : prediction.trees) {
        std::cout << tree.tree << '\t' << tree.leaf_id;
        for (std::size_t dimension = 0; dimension < tree.contributions.size(); ++dimension)
          std::cout << '\t' << tree.contributions[dimension];
        std::cout << '\n';
      }
    }
  } else if (command == "explain") write_evidence(make_evidence(prediction), std::cout);
  else if (command == "compare") {
    const auto reference = ReferenceEvaluator(source).evaluate(row);
    const auto difference = compare_predictions(prediction, reference);
    std::cout << (difference.equal ? "MATCH" : "MISMATCH") << " delta=";
    for (std::size_t dimension = 0; dimension < difference.score_delta.size(); ++dimension) {
      if (dimension) std::cout << ',';
      std::cout << std::setprecision(17) << difference.score_delta[dimension];
    }
    std::cout << '\n';
    for (const auto& problem : difference.problems) std::cout << problem << '\n';
    return difference.equal ? 0 : 1;
  } else { usage(); return 2; }
  return 0;
} catch (const std::exception& error) {
  std::cerr << "treecaliper: " << error.what() << '\n'; return 1;
}

