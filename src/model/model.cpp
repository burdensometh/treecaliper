#include "treecaliper/model.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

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

std::string join(const std::vector<std::string>& values, char delimiter) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) out << delimiter;
    out << values[i];
  }
  return out.str();
}

// Labels are written as `label=code` pairs, code separated. A label token
// therefore may not contain commas, equals signs or spaces.
std::string join_labels(const std::map<std::int32_t, std::string>& labels) {
  if (labels.empty()) return "-";
  std::ostringstream out;
  bool first = true;
  for (const auto& [code, label] : labels) {
    if (!first) out << ',';
    first = false;
    out << label << '=' << code;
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

// Write a categorical split using stable labels whenever every matched code
// has one, so split text mirrors the label vocabulary the author wrote. Any
// code without a label keeps the set in integer form.
std::string join_category_set(const FeatureDictionary& dictionary, const Node& node) {
  for (const auto code : node.categories)
    if (!dictionary.find_code_label(node.feature_id, code)) return join_categories(node.categories);
  std::ostringstream out;
  for (std::size_t i = 0; i < node.categories.size(); ++i) {
    if (i) out << ',';
    out << *dictionary.find_code_label(node.feature_id, node.categories[i]);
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

std::int32_t parse_i32(const std::string& value, std::size_t line) {
  std::size_t used = 0;
  long result{};
  try { result = std::stol(value, &used); }
  catch (...) { throw std::runtime_error("line " + std::to_string(line) + ": invalid integer " + value); }
  if (used != value.size() || result < INT32_MIN || result > INT32_MAX)
    throw std::runtime_error("line " + std::to_string(line) + ": integer out of range");
  return static_cast<std::int32_t>(result);
}

// A token is a legacy integer code when it is a complete signed decimal
// integer. Anything else is treated as a stable categorical label.
bool looks_integer(const std::string& value) {
  if (value.empty()) return false;
  std::size_t used = 0;
  long parsed{};
  try { parsed = std::stol(value, &used); } catch (...) { return false; }
  (void)parsed;
  return used == value.size();
}

bool valid_label(const std::string& label) {
  if (label.empty() || label == "-" || label == "?" || label == "MISSING") return false;
  if (looks_integer(label)) return false;
  for (const char character : label)
    if (character == ',' || character == '=' || std::isspace(static_cast<unsigned char>(character))) return false;
  return true;
}

std::map<std::int32_t, std::string> parse_labels(const std::string& token, std::size_t line) {
  std::map<std::int32_t, std::string> result;
  if (token == "-") return result;
  std::istringstream input(token);
  for (std::string part; std::getline(input, part, ',');) {
    const auto equal = part.find('=');
    if (part.empty() || equal == std::string::npos || equal == 0 || equal + 1 == part.size() ||
        part.find('=', equal + 1) != std::string::npos)
      throw std::runtime_error("line " + std::to_string(line) + ": malformed category label " + part);
    std::string label = part.substr(0, equal);
    std::string code_text = part.substr(equal + 1);
    // Labels can never look numeric, so a numeric left side unambiguously
    // means the pair was written `code=label`. Both orientations are accepted.
    if (looks_integer(label)) std::swap(label, code_text);
    if (!valid_label(label))
      throw std::runtime_error("line " + std::to_string(line) + ": invalid category label " + label);
    if (!looks_integer(code_text))
      throw std::runtime_error("line " + std::to_string(line) + ": category code is not an integer " + code_text);
    const std::int32_t code = parse_i32(code_text, line);
    for (const auto& [existing_code, existing_label] : result) {
      if (existing_code == code)
        throw std::runtime_error("line " + std::to_string(line) + ": duplicate category code " + std::to_string(code));
      if (existing_label == label)
        throw std::runtime_error("line " + std::to_string(line) + ": duplicate category label " + label);
    }
    result[code] = label;
  }
  return result;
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

std::optional<std::int32_t> FeatureDictionary::find_label(std::uint32_t id, std::string_view label) const {
  auto it = ids_.find(id);
  if (it == ids_.end()) throw std::out_of_range("unknown feature id " + std::to_string(id));
  const auto& spec = entries_[it->second];
  for (const auto& [code, name] : spec.labels)
    if (name == label) return code;
  return std::nullopt;
}

const std::string* FeatureDictionary::find_code_label(std::uint32_t id, std::int32_t code) const noexcept {
  const auto it = ids_.find(id);
  if (it == ids_.end()) return nullptr;
  const auto& labels = entries_[it->second].labels;
  const auto found = labels.find(code);
  return found == labels.end() ? nullptr : &found->second;
}

const std::map<std::int32_t, std::string>& FeatureDictionary::labels(std::uint32_t id) const {
  const auto it = ids_.find(id);
  if (it == ids_.end()) throw std::out_of_range("unknown feature id " + std::to_string(id));
  return entries_[it->second].labels;
}

void FeatureDictionary::validate() const {
  if (entries_.empty()) throw std::invalid_argument("feature dictionary is empty");
  if (ids_.size() != entries_.size()) throw std::logic_error("dictionary id index is inconsistent");
  for (const auto& spec : entries_) {
    if (!spec.labels.empty() && spec.kind != FeatureKind::Categorical)
      throw std::invalid_argument("numeric feature " + spec.name + " declares category labels");
    std::set<std::string> labels;
    for (const auto& [code, label] : spec.labels) {
      if (!valid_label(label))
        throw std::invalid_argument("feature " + spec.name + " has an invalid category label " + label);
      if (!labels.insert(label).second)
        throw std::invalid_argument("feature " + spec.name + " declares category label " + label + " twice");
    }
  }
}

void Ensemble::validate() const {
  if (format_version != 1 && format_version != 2) throw std::invalid_argument("unsupported model version");
  if (!std::isfinite(base_score)) throw std::invalid_argument("base score is not finite");
  if (revision.empty()) throw std::invalid_argument("model revision is empty");
  dictionary.validate();
  if (trees.empty()) throw std::invalid_argument("ensemble has no trees");
  std::set<std::string> names;
  for (const auto& tree : trees) {
    if (tree.name.empty() || !names.insert(tree.name).second) throw std::invalid_argument("tree name is empty or duplicated");
    if (tree.group.empty()) throw std::invalid_argument("tree group is empty");
    if (!std::isfinite(tree.weight)) throw std::invalid_argument("tree weight is not finite");
    if (tree.nodes.empty()) throw std::invalid_argument("tree has no nodes");
    for (std::size_t index = 0; index < tree.nodes.size(); ++index) {
      const auto& node = tree.nodes[index];
      if (node.source_id != index) throw std::invalid_argument("tree node ids must be dense and ordered");
      if (node.leaf) {
        if (!std::isfinite(node.leaf_value)) throw std::invalid_argument("leaf value is not finite");
        continue;
      }
      const auto& feature = dictionary.by_id(node.feature_id);
      if (node.left >= tree.nodes.size() || node.right >= tree.nodes.size())
        throw std::invalid_argument("node child is outside tree");
      if (node.left == index || node.right == index) throw std::invalid_argument("node is its own child");
      if (node.split == SplitKind::NumericLessEqual) {
        if (feature.kind != FeatureKind::Numeric || !std::isfinite(node.threshold))
          throw std::invalid_argument("numeric split does not match feature");
        if (node.unknown != MissingDirection::Right)
          throw std::invalid_argument("numeric split cannot declare an unknown direction");
      } else {
        if (feature.kind != FeatureKind::Categorical || node.categories.empty())
          throw std::invalid_argument("categorical split does not match feature or has no categories");
        // Codes need not carry a declared label: legacy integer callers still
        // address categories by number, and only labeled submissions are
        // resolved through the dictionary.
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

  // Pass one: header fields and the feature dictionary. Categorical splits may
  // name stable labels, so the dictionary must exist before trees are read.
  std::uint64_t dictionary_generation = 1;
  std::vector<FeatureSpec> features;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const auto line_number = lines[i].first;
    const auto& token = lines[i].second;
    const auto& op = token[0];
    if (op == "REVISION" && token.size() == 2) model.revision = token[1];
    else if (op == "BASE" && token.size() == 2) model.base_score = parse_double(token[1], line_number);
    else if (op == "DICTIONARY" && token.size() == 2) dictionary_generation = std::stoull(token[1]);
    else if (op == "FEATURE" && (token.size() == 5 || token.size() == 6)) {
      FeatureSpec feature;
      feature.id = parse_u32(token[1], line_number);
      feature.name = token[2];
      if (token[3] == "NUM") feature.kind = FeatureKind::Numeric;
      else if (token[3] == "CAT") feature.kind = FeatureKind::Categorical;
      else throw std::runtime_error("line " + std::to_string(line_number) + ": unknown feature kind");
      feature.aliases = split(token[4], ',');
      if (token.size() == 6) {
        if (feature.kind != FeatureKind::Categorical)
          throw std::runtime_error("line " + std::to_string(line_number) + ": numeric feature cannot declare labels");
        feature.labels = parse_labels(token[5], line_number);
      }
      features.push_back(std::move(feature));
    } else if (op == "TREE" || op == "LEAF" || op == "NODE" || op == "ENDTREE") {
      // Trees are read in pass two once the dictionary is complete.
      continue;
    } else if (op == "REVISION" || op == "BASE" || op == "DICTIONARY" || op == "FEATURE") {
      throw std::runtime_error("line " + std::to_string(line_number) + ": malformed statement");
    } else {
      throw std::runtime_error("line " + std::to_string(line_number) + ": unrecognized statement");
    }
  }
  model.dictionary = FeatureDictionary(dictionary_generation);
  for (auto& feature : features) model.dictionary.add(std::move(feature));
  model.dictionary.validate();

  // Pass two: trees. Categorical hits may be written as stable labels, which
  // are resolved through the dictionary; integer tokens stay raw codes.
  std::optional<Tree> current;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const auto line_number = lines[i].first;
    const auto& token = lines[i].second;
    const auto& op = token[0];
    if (op != "TREE" && op != "LEAF" && op != "NODE" && op != "ENDTREE") continue;
    if (op == "TREE" && token.size() == 4) {
      if (current) throw std::runtime_error("line " + std::to_string(line_number) + ": nested tree");
      current = Tree{token[1], token[2], parse_double(token[3], line_number), {}};
    } else if (op == "LEAF" && token.size() == 3 && current) {
      Node node;
      node.source_id = parse_u32(token[1], line_number);
      node.leaf = true;
      node.leaf_value = parse_double(token[2], line_number);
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
        // v2 nodes accept an optional trailing `UNKNOWN LEFT|RIGHT` clause.
        // Without it an unknown categorical label defaults to RIGHT, which
        // cannot disturb raw integer codes because those are always known.
        const bool annotated = token.size() == 11;
        if (token.size() != 9 && !annotated) throw std::runtime_error("line " + std::to_string(line_number) + ": invalid v2 node");
        node.source_id = parse_u32(token[1], line_number);
        node.feature_id = parse_u32(token[3], line_number);
        node.missing = token[5] == "LEFT" ? MissingDirection::Left : token[5] == "RIGHT" ? MissingDirection::Right : throw std::runtime_error("invalid missing direction");
        node.unknown = MissingDirection::Right;
        node.left = parse_u32(token[6], line_number);
        node.right = parse_u32(token[7], line_number);
        if (token[2] == "NUM") {
          if (annotated) throw std::runtime_error("line " + std::to_string(line_number) + ": numeric node cannot declare an unknown direction");
          node.split = SplitKind::NumericLessEqual;
          node.threshold = parse_double(token[4], line_number);
        } else if (token[2] == "CAT") {
          node.split = SplitKind::CategoryIn;
          const auto& feature = model.dictionary.by_id(node.feature_id);
          if (feature.kind != FeatureKind::Categorical) throw std::runtime_error("line " + std::to_string(line_number) + ": categorical split names a numeric feature");
          for (const auto& value : split(token[4], ',')) {
            if (looks_integer(value)) {
              node.categories.push_back(parse_i32(value, line_number));
            } else {
              const auto code = model.dictionary.find_label(node.feature_id, value);
              if (!code) throw std::runtime_error("line " + std::to_string(line_number) + ": unknown category label " + value);
              node.categories.push_back(*code);
            }
          }
        } else throw std::runtime_error("line " + std::to_string(line_number) + ": unknown split kind");
        if (annotated) {
          if (token[8] != "UNKNOWN" || token[10] != "END") throw std::runtime_error("line " + std::to_string(line_number) + ": malformed unknown clause");
          node.unknown = token[9] == "LEFT" ? MissingDirection::Left : token[9] == "RIGHT" ? MissingDirection::Right : throw std::runtime_error("invalid unknown direction");
        } else if (token[8] != "END") {
          throw std::runtime_error("line " + std::to_string(line_number) + ": missing END marker");
        }
      }
      current->nodes.push_back(std::move(node));
    } else if (op == "ENDTREE" && token.size() == 1 && current) {
      model.trees.push_back(std::move(*current));
      current.reset();
    } else throw std::runtime_error("line " + std::to_string(line_number) + ": unrecognized or misplaced statement");
  }
  if (current) throw std::runtime_error("unterminated tree");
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
  output << "BASE " << std::setprecision(17) << model.base_score << '\n';
  output << "DICTIONARY " << model.dictionary.generation() << '\n';
  for (const auto& feature : model.dictionary.entries()) {
    output << "FEATURE " << feature.id << ' ' << feature.name << ' ' << (feature.kind == FeatureKind::Numeric ? "NUM" : "CAT") << ' ' << (feature.aliases.empty() ? "-" : join(feature.aliases, ','));
    if (feature.kind == FeatureKind::Categorical && !feature.labels.empty()) output << ' ' << join_labels(feature.labels);
    output << '\n';
  }
  for (const auto& tree : model.trees) {
    output << "TREE " << tree.name << ' ' << tree.group << ' ' << std::setprecision(17) << tree.weight << '\n';
    for (const auto& node : tree.nodes) {
      if (node.leaf) output << "LEAF " << node.source_id << ' ' << std::setprecision(17) << node.leaf_value << '\n';
      else if (model.format_version == 1)
        output << "NODE " << node.source_id << " NUM " << node.feature_id << ' ' << std::setprecision(17) << node.threshold << ' ' << node.left << ' ' << node.right << '\n';
      else if (node.split == SplitKind::NumericLessEqual)
        output << "NODE " << node.source_id << " NUM " << node.feature_id << ' ' << std::to_string(node.threshold) << ' ' << to_string(node.missing) << ' ' << node.left << ' ' << node.right << " END\n";
      else
        output << "NODE " << node.source_id << " CAT " << node.feature_id << ' ' << join_category_set(model.dictionary, node) << ' ' << to_string(node.missing) << ' ' << node.left << ' ' << node.right << (node.unknown == MissingDirection::Right ? std::string() : " UNKNOWN " + to_string(node.unknown)) << " END\n";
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
