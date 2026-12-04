#include "treecaliper/compiled.hpp"
#include "treecaliper/diff.hpp"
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
  std::cerr << "usage:\n  treecaliper_cli inspect MODEL\n  treecaliper_cli score MODEL ROW...\n"
            << "  treecaliper_cli explain MODEL ROW...\n  treecaliper_cli compare MODEL ROW...\n"
            << "  treecaliper_cli diff OLD_MODEL NEW_MODEL [--group GROUP] [--out REPORT] ROW...\n"
            << "  treecaliper_cli reopen OLD_MODEL NEW_MODEL REPORT\n";
}
std::string row_text(int argc, char** argv, int start) {
  std::ostringstream out; for (int i = start; i < argc; ++i) { if (i != start) out << ' '; out << argv[i]; } return out.str();
}
void print_diff(const RevisionDiff& diff) {
  std::cout << "old_revision=" << diff.old_revision << " new_revision=" << diff.new_revision
            << " group=" << (diff.group.value_or("ALL")) << '\n';
  std::cout << "feature_bridges=" << diff.feature_bridges.size() << '\n';
  for (const auto& link : diff.matched)
    std::cout << (link.included ? "MATCH" : "MATCH*") << '\t' << link.old_name << '\t'
              << link.new_name << '\t' << std::setprecision(17) << link.old_contribution << '\t'
              << link.new_contribution << '\t' << link.delta << '\n';
  for (const auto& link : diff.renamed)
    std::cout << (link.included ? "RENAME" : "RENAME*") << '\t' << link.old_name << '\t'
              << link.new_name << '\t' << std::setprecision(17) << link.old_contribution << '\t'
              << link.new_contribution << '\t' << link.delta << '\n';
  for (const auto& side : diff.added)
    std::cout << (side.included ? "ADDED" : "ADDED*") << '\t' << side.name << '\t' << side.group
              << '\t' << std::setprecision(17) << side.contribution << '\n';
  for (const auto& side : diff.removed)
    std::cout << (side.included ? "REMOVED" : "REMOVED*") << '\t' << side.name << '\t' << side.group
              << '\t' << std::setprecision(17) << side.contribution << '\n';
  std::cout << "excluded_trees=" << diff.excluded_trees << '\n';
  for (const auto& item : diff.groups)
    std::cout << "GROUP\t" << item.group << '\t' << std::setprecision(17) << item.old_contribution
              << '\t' << item.new_contribution << '\t' << item.delta << '\n';
  std::cout << "BASE\t" << std::setprecision(17) << diff.old_base << '\t' << diff.new_base << '\t'
            << diff.base_delta << '\n';
  std::cout << "SCORE\t" << std::setprecision(17) << diff.old_score << '\t' << diff.new_score << '\t'
            << diff.score_delta << '\n';
  std::cout << (diff.reconciled ? "RECONCILED" : "NOT_RECONCILED") << '\n';
}
}

int main(int argc, char** argv) try {
  if (argc < 3) { usage(); return 2; }
  const std::string command = argv[1];
  if (command == "diff" || command == "reopen") {
    if (command == "diff") {
      if (argc < 5) { usage(); return 2; }
      const auto old_source = load_model(argv[2]);
      const auto new_source = load_model(argv[3]);
      std::optional<std::string> group;
      std::optional<std::string> report_path;
      int index = 4;
      while (index < argc) {
        const std::string flag = argv[index];
        if (flag == "--group") { if (index + 1 >= argc) { usage(); return 2; } group = argv[++index]; }
        else if (flag == "--out") { if (index + 1 >= argc) { usage(); return 2; } report_path = argv[++index]; }
        else break;
        ++index;
      }
      if (index >= argc) { usage(); return 2; }
      auto diff = build_revision_diff(old_source, new_source, row_text(argc, argv, index),
                                      "cli-row", group);
      print_diff(diff);
      if (report_path) {
        std::ofstream report(*report_path, std::ios::trunc);
        if (!report) throw std::runtime_error("cannot write diff report " + *report_path);
        write_diff(diff, report);
      } else {
        write_diff(diff, std::cout);
      }
      return diff.reconciled ? 0 : 1;
    }
    if (argc != 5) { usage(); return 2; }
    const auto old_source = load_model(argv[2]);
    const auto new_source = load_model(argv[3]);
    std::ifstream report(argv[4]);
    if (!report) throw std::runtime_error("cannot open diff report " + std::string(argv[4]));
    const auto recorded = parse_diff(report);
    const auto verification = verify_diff(old_source, new_source, recorded);
    std::cout << (verification.valid ? "VERIFIED" : "REJECTED") << ' ' << verification.code
              << ' ' << verification.detail << '\n';
    return verification.valid ? 0 : 1;
  }
  const auto source = load_model(argv[2]);
  const auto compiled = Compiler{}.compile(source);
  if (command == "inspect") {
    std::cout << "revision=" << compiled.revision << " fingerprint=" << compiled.fingerprint
              << " dictionary_generation=" << compiled.dictionary_generation
              << " features=" << compiled.dictionary.entries().size() << " trees=" << compiled.trees.size() << '\n';
    return 0;
  }
  if (argc < 4) { usage(); return 2; }
  const auto row = parse_row(row_text(argc, argv, 3), source.dictionary, "cli-row");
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

