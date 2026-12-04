#include "treecaliper/model.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

double parse_double(const std::string& value, std::size_t line);

std::vector<std::string> words(const std::string& line) {
  std::istringstream in(line);
  std::vector<std::string> result;
  for (std::string word; in >> word;) result.push_back(std::move(word));
  return result;
}

std::vector<std::string> split(const std::string& text, char delimiter) {
  std::vector<std::string> result;
  std::istringstream input(text);
  for (std::string part; std::getline(input, part, delimiter);) {
    if (!part.empty() && part != "-") result.push_back(part);
  }
  return result;
}

std::vector<std::string> split_values(const std::vector<std::string>& tokens, std::size_t start) {
  std::vector<std::string> result;
  for (std::size_t i = start; i < tokens.size(); ++i)
    for (auto& part : split(tokens[i], ',')) result.push_back(std::move(part));
  return result;
}

std::vector<double> parse_vector(const std::vector<std::string>& parts, std::size_t line) {
  std::vector<double> result;
  result.reserve(parts.size());
  for (const auto& part : parts) result.push_back(parse_double(part, line));
  return result;
}

std::string join(const std::vector<std::string>& values, char delimiter) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << delimiter;
    out << values[i];
  }
  return out.str();
}

std::string join_values(const std::vector<double>& values) {
  std::ostringstream out;
  out << std::setprecision(17);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
  }
  return out.str();
}

std::string join_dimensions(const std::vector<std::uint32_t>& values) {
  std::vector<std::uint32_t> ordered = values;
  std::sort(ordered.begin(), ordered.end());
  std::ostringstream out;
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    if (i) out << ',';
    out << ordered[i];
  }
  return out.str();
}

std::string join_categories(const std::vector<std::int32_t>& values) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << ',';
    out << values[i];
  }
  return out.str();
}

double parse_double(const std::string& value, std::size_t line) {
  std::size_t used = 0;
  double result{};
  try { result = std::stod(value, &used); }
  catch (...) { throw std::runtime_error("line " + std::to_string(line) + ": invalid number " + value); }
  if (used != value.size() || !std::isfinite(result))
    throw std::runtime_error("line " + std::to_string(line) + ": non-finite or malformed number");
  return result;
}

std::uint32_t parse_u32(const std::string& value, std::size_t line) {
  std::size_t used = 0;
  unsigned long result{};
  try { result = std::stoul(value, &used); }
  catch (...) { throw std::runtime_error("line " + std::to_string(line) + ": invalid integer " + value); }
  if (used != value.size() || result > 0xffffffffUL)
    throw std::runtime_error("line " + std::to_string(line) + ": integer out of range");
  return static_cast<std::uint32_t>(result);
}

}  // namespace

FeatureDictionary::FeatureDictionary(std::uint64_t generation) : generation_(generation) {
  if (generation == 0) throw std::invalid_argument("dictionary generation must be non-zero");
}

void FeatureDictionary::add(FeatureSpec spec) {
  if (spec.name.empty()) throw std::invalid_argument("feature name is empty");
  if (ids_.contains(spec.id)) throw std::invalid_argument("duplicate feature id " + std::to_string(spec.id));
  auto reserve_name = [&](const std::string& name) {
    if (name.empty() || names_.contains(name)) throw std::invalid_argument("duplicate feature name or alias " + name);
  };
  reserve_name(spec.name);
  for (const auto& alias : spec.aliases) reserve_name(alias);
  const auto index = entries_.size();
  ids_[spec.id] = index;
  names_[spec.name] = index;
  for (const auto& alias : spec.aliases) names_[alias] = index;
  entries_.push_back(std::move(spec));
}

const FeatureSpec& FeatureDictionary::by_id(std::uint32_t id) const {
  auto it = ids_.find(id);
  if (it == ids_.end()) throw std::out_of_range("unknown feature id " + std::to_string(id));
  return entries_[it->second];
}

const FeatureSpec& FeatureDictionary::by_name(std::string_view name) const {
  auto it = names_.find(std::string(name));
  if (it == names_.end()) throw std::out_of_range("unknown feature name " + std::string(name));
  return entries_[it->second];
}

bool FeatureDictionary::contains_id(std::uint32_t id) const noexcept { return ids_.contains(id); }

void FeatureDictionary::validate() const {
  if (entries_.empty()) throw std::invalid_argument("feature dictionary is empty");
  if (ids_.size() != entries_.size()) throw std::logic_error("dictionary id index is inconsistent");
}

void Ensemble::validate() const {
  if (format_version != 1 && format_version != 2 && format_version != 3)
    throw std::invalid_argument("unsupported model version");
  if (revision.empty()) throw std::invalid_argument("model revision is empty");
  if (format_version == 3 && targets.empty())
    throw std::invalid_argument("multi-target model must declare at least one target");
  if (format_version != 3 && !targets.empty())
    throw std::invalid_argument("named targets require model version 3");
  const std::size_t dimensions = this->dimensions();
  std::set<std::string> target_names;
  for (const auto& target : targets) {
    if (target.empty()) throw std::invalid_argument("target name is empty");
    if (target.find_first_of(" \t\r,") != std::string::npos)
      throw std::invalid_argument("target name contains whitespace or delimiter: " + target);
    if (!target_names.insert(target).second)
      throw std::invalid_argument("duplicate target name " + target);
  }
  // A scalar model keeps the legacy implicit base of zero when BASE is absent;
  // a multi-target model must declare a base value for every target.
  if (base_scores.empty()) {
    if (dimensions != 1)
      throw std::invalid_argument("base vector is empty");
  } else if (base_scores.size() != dimensions) {
    throw std::invalid_argument("base vector length does not match declared targets");
  }
  for (const auto value : base_scores)
    if (!std::isfinite(value)) throw std::invalid_argument("base score is not finite");
  dictionary.validate();
  if (trees.empty()) throw std::invalid_argument("ensemble has no trees");
  std::set<std::string> names;
  for (const auto& tree : trees) {
    if (tree.name.empty() || !names.insert(tree.name).second) throw std::invalid_argument("tree name is empty or duplicated");
    if (tree.group.empty()) throw std::invalid_argument("tree group is empty");
    if (!std::isfinite(tree.weight)) throw std::invalid_argument("tree weight is not finite");
    if (format_version == 3) {
      if (tree.dimensions.empty())
        throw std::invalid_argument("tree " + tree.name + " declares no target dimensions");
      std::set<std::uint32_t> seen;
      for (const auto dimension : tree.dimensions) {
        if (dimension >= dimensions)
          throw std::invalid_argument("tree " + tree.name + " references an undeclared target dimension");
        if (!seen.insert(dimension).second)
          throw std::invalid_argument("tree " + tree.name + " repeats a target dimension");
      }
    } else if (!tree.dimensions.empty() &&
               (tree.dimensions.size() != 1 || tree.dimensions.front() != 0)) {
      throw std::invalid_argument("scalar model trees may only target the implicit dimension 0");
    }
    if (tree.nodes.empty()) throw std::invalid_argument("tree has no nodes");
    for (std::size_t index = 0; index < tree.nodes.size(); ++index) {
      const auto& node = tree.nodes[index];
      if (node.source_id != index) throw std::invalid_argument("tree node ids must be dense and ordered");
      if (node.leaf) {
        if (node.leaf_values.size() != dimensions)
          throw std::invalid_argument("leaf vector length does not match declared targets");
        for (const auto value : node.leaf_values)
          if (!std::isfinite(value)) throw std::invalid_argument("leaf value is not finite");
        continue;
      }
      if (!node.leaf_values.empty())
        throw std::invalid_argument("non-leaf node carries a leaf vector");
      const auto& feature = dictionary.by_id(node.feature_id);
      if (node.left >= tree.nodes.size() || node.right >= tree.nodes.size())
        throw std::invalid_argument("node child is outside tree");
      if (node.left == index || node.right == index) throw std::invalid_argument("node is its own child");
      if (node.split == SplitKind::NumericLessEqual) {
        if (feature.kind != FeatureKind::Numeric || !std::isfinite(node.threshold))
          throw std::invalid_argument("numeric split does not match feature");
      } else {
        if (feature.kind != FeatureKind::Categorical || node.categories.empty())
          throw std::invalid_argument("categorical split does not match feature or has no categories");
      }
    }
  }
}

Ensemble parse_model(std::istream& input) {
  std::vector<std::pair<std::size_t, std::vector<std::string>>> lines;
  for (std::string line; std::getline(input, line);) {
    const auto number = lines.size() + 1;
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') continue;
    auto tokens = words(line.substr(first));
    if (!tokens.empty()) lines.push_back({number, std::move(tokens)});
  }
  if (lines.empty()) throw std::runtime_error("model input is empty");
  const auto& header = lines.front().second;
  if (header.size() != 2 || header[0] != "TREECALIPER") throw std::runtime_error("missing TREECALIPER header");
  const auto version = parse_u32(header[1], lines.front().first);
  Ensemble model;
  model.format_version = version;
  std::uint64_t dictionary_generation = 1;
  std::vector<FeatureSpec> features;
  std::optional<Tree> current;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const auto line_number = lines[i].first;
    const auto& token = lines[i].second;
    const auto& op = token[0];
    if (op == "REVISION" && token.size() == 2) model.revision = token[1];
    else if (op == "BASE" && token.size() >= 2) {
      if (version == 3) {
        model.base_scores = parse_vector(split_values(token, 1), line_number);
      } else {
        if (token.size() != 2) throw std::runtime_error("line " + std::to_string(line_number) + ": invalid base score");
        model.base_scores = {parse_double(token[1], line_number)};
      }
    } else if (op == "TARGETS") {
      if (version != 3 || token.size() < 2)
        throw std::runtime_error("line " + std::to_string(line_number) + ": invalid target declaration");
      if (!model.targets.empty())
        throw std::runtime_error("line " + std::to_string(line_number) + ": duplicate target declaration");
      for (std::size_t t = 1; t < token.size(); ++t) {
        for (auto& name : split(token[t], ',')) model.targets.push_back(std::move(name));
      }
    } else if (op == "DICTIONARY" && token.size() == 2) dictionary_generation = std::stoull(token[1]);
    else if (op == "FEATURE" && token.size() == 5) {
      FeatureSpec feature;
      feature.id = parse_u32(token[1], line_number);
      feature.name = token[2];
      if (token[3] == "NUM") feature.kind = FeatureKind::Numeric;
      else if (token[3] == "CAT") feature.kind = FeatureKind::Categorical;
      else throw std::runtime_error("line " + std::to_string(line_number) + ": unknown feature kind");
      feature.aliases = split(token[4], ',');
      features.push_back(std::move(feature));
    } else if (op == "TREE") {
      if (current) throw std::runtime_error("line " + std::to_string(line_number) + ": nested tree");
      if (version == 1 || version == 2) {
        if (token.size() != 4) throw std::runtime_error("line " + std::to_string(line_number) + ": invalid tree header");
        current = Tree{token[1], token[2], {}, parse_double(token[3], line_number), {}};
      } else {
        if (token.size() != 5) throw std::runtime_error("line " + std::to_string(line_number) + ": invalid v3 tree header");
        current = Tree{token[1], token[2], {}, parse_double(token[4], line_number), {}};
        for (auto& part : split(token[3], ',')) current->dimensions.push_back(parse_u32(part, line_number));
        // Ownership is recorded in canonical target order so a repackaged
        // model is byte-for-byte stable regardless of input ordering.
        std::sort(current->dimensions.begin(), current->dimensions.end());
      }
    } else if (op == "LEAF" && current && token.size() == 3) {
      Node node;
      node.source_id = parse_u32(token[1], line_number);
      node.leaf = true;
      if (version == 3) {
        node.leaf_values = parse_vector(split_values(token, 2), line_number);
      } else {
        node.leaf_values = {parse_double(token[2], line_number)};
      }
      current->nodes.push_back(std::move(node));
    } else if (op == "NODE" && current) {
      Node node;
      if (version == 1) {
        if (token.size() != 7 || token[2] != "NUM") throw std::runtime_error("line " + std::to_string(line_number) + ": invalid v1 node");
        node.source_id = parse_u32(token[1], line_number);
        node.split = SplitKind::NumericLessEqual;
        node.feature_id = parse_u32(token[3], line_number);
        node.threshold = parse_double(token[4], line_number);
        node.missing = MissingDirection::Left;
        node.left = parse_u32(token[5], line_number);
        node.right = parse_u32(token[6], line_number);
      } else {
        if (token.size() != 9) throw std::runtime_error("line " + std::to_string(line_number) + ": invalid v2 node");
        node.source_id = parse_u32(token[1], line_number);
        node.feature_id = parse_u32(token[3], line_number);
        node.missing = token[5] == "LEFT" ? MissingDirection::Left : token[5] == "RIGHT" ? MissingDirection::Right : throw std::runtime_error("invalid missing direction");
        node.left = parse_u32(token[6], line_number);
        node.right = parse_u32(token[7], line_number);
        if (token[2] == "NUM") {
          node.split = SplitKind::NumericLessEqual;
          node.threshold = parse_double(token[4], line_number);
        } else if (token[2] == "CAT") {
          node.split = SplitKind::CategoryIn;
          for (const auto& value : split(token[4], ',')) node.categories.push_back(static_cast<std::int32_t>(std::stol(value)));
        } else throw std::runtime_error("line " + std::to_string(line_number) + ": unknown split kind");
        if (token[8] != "END") throw std::runtime_error("line " + std::to_string(line_number) + ": missing END marker");
      }
      current->nodes.push_back(std::move(node));
    } else if (op == "ENDTREE" && token.size() == 1 && current) {
      model.trees.push_back(std::move(*current));
      current.reset();
    } else throw std::runtime_error("line " + std::to_string(line_number) + ": unrecognized or misplaced statement");
  }
  if (current) throw std::runtime_error("unterminated tree");
  model.dictionary = FeatureDictionary(dictionary_generation);
  for (auto& feature : features) model.dictionary.add(std::move(feature));
  model.validate();
  return model;
}

Ensemble load_model(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open model " + path.string());
  return parse_model(input);
}

void write_model(const Ensemble& model, std::ostream& output) {
  model.validate();
  output << "TREECALIPER " << model.format_version << '\n';
  output << "REVISION " << model.revision << '\n';
  if (model.format_version == 3) {
    output << "TARGETS " << join(model.targets, ',') << '\n';
    output << "BASE " << join_values(model.base_scores) << '\n';
  } else {
    output << "BASE " << std::setprecision(17) << model.base_scores.front() << '\n';
  }
  output << "DICTIONARY " << model.dictionary.generation() << '\n';
  for (const auto& feature : model.dictionary.entries())
    output << "FEATURE " << feature.id << ' ' << feature.name << ' ' << (feature.kind == FeatureKind::Numeric ? "NUM" : "CAT") << ' ' << (feature.aliases.empty() ? "-" : join(feature.aliases, ',')) << '\n';
  for (const auto& tree : model.trees) {
    if (model.format_version == 3)
      output << "TREE " << tree.name << ' ' << tree.group << ' ' << join_dimensions(tree.dimensions) << ' ' << std::setprecision(17) << tree.weight << '\n';
    else
      output << "TREE " << tree.name << ' ' << tree.group << ' ' << std::setprecision(17) << tree.weight << '\n';
    for (const auto& node : tree.nodes) {
      if (node.leaf) {
        if (model.format_version == 3) output << "LEAF " << node.source_id << ' ' << join_values(node.leaf_values) << '\n';
        else output << "LEAF " << node.source_id << ' ' << std::setprecision(17) << node.leaf_values.front() << '\n';
      }
      else if (model.format_version == 1)
        output << "NODE " << node.source_id << " NUM " << node.feature_id << ' ' << std::setprecision(17) << node.threshold << ' ' << node.left << ' ' << node.right << '\n';
      else
        output << "NODE " << node.source_id << ' ' << (node.split == SplitKind::NumericLessEqual ? "NUM" : "CAT") << ' ' << node.feature_id << ' ' << (node.split == SplitKind::NumericLessEqual ? std::to_string(node.threshold) : join_categories(node.categories)) << ' ' << to_string(node.missing) << ' ' << node.left << ' ' << node.right << " END\n";
    }
    output << "ENDTREE\n";
  }
}

void save_model(const Ensemble& model, const std::filesystem::path& path) {
  const auto temporary = path.string() + ".tmp";
  { std::ofstream output(temporary, std::ios::trunc); if (!output) throw std::runtime_error("cannot write model"); write_model(model, output); output.flush(); if (!output) throw std::runtime_error("model write failed"); }
  std::filesystem::rename(temporary, path);
}

std::string canonical_model_text(const Ensemble& model) { std::ostringstream out; write_model(model, out); return out.str(); }
std::string to_string(FeatureKind kind) { return kind == FeatureKind::Numeric ? "NUM" : "CAT"; }
std::string to_string(SplitKind kind) { return kind == SplitKind::NumericLessEqual ? "NUM" : "CAT"; }
std::string to_string(MissingDirection direction) { return direction == MissingDirection::Left ? "LEFT" : "RIGHT"; }

}  // namespace treecaliper
