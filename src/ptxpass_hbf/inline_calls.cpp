#include "inline_calls.hpp"

#include "ptx_memory_op.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace hbfsim::ptx {
namespace {

using Lines = std::vector<std::string>;

struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Body {
    std::string name;
    bool entry{false};
    std::size_t begin{0}, open{0}, close{0};  // header line, line of '{', line of the last '}'
    bool loads{false};
    std::set<std::string> calls;              // functions it calls directly
};

std::string code_of(const std::string& line)
{
    const auto at = line.find("//");
    auto text = at == std::string::npos ? line : line.substr(0, at);
    const auto last = text.find_last_not_of(" \t\r");
    return last == std::string::npos ? std::string{} : text.substr(0, last + 1);
}

bool word_character(char c)
{
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

bool names(const std::string& text, const std::string& word)
{
    for (auto at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
        const auto end = at + word.size();
        if ((at == 0 || !word_character(text[at - 1])) && (end == text.size() || !word_character(text[end]))) return true;
    }
    return false;
}

const std::regex& call_expression()
{
    static const std::regex expression(
        R"(^\s*call(\.uni)?\s+(?:\(\s*([\w$]+)\s*\)\s*,\s*)?([A-Za-z_$][\w$]*)\s*(?:,\s*\(([^)]*)\)\s*)?;)");
    return expression;
}

// Function definitions of the module, in order.
std::vector<Body> bodies(const Lines& lines)
{
    static const std::regex head(R"(^\s*(?:\.(?:visible|weak|extern)\s+)*\.(entry|func)\s+(?:\([^()]*\)\s*)?([A-Za-z_$][\w$]*))");
    std::vector<Body> found;
    std::optional<Body> current;
    int depth = 0;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto line = code_of(lines[i]);
        std::smatch match;
        if (depth == 0 && std::regex_search(line, match, head)) {
            current = Body{};
            current->name = match[2].str();
            current->entry = match[1].str() == "entry";
            current->begin = i;
        }
        if (depth == 0 && current && line.find(';') != std::string::npos && line.find('{') == std::string::npos) {
            current.reset();  // a prototype
            continue;
        }
        if (depth > 0 && current) {
            if (const auto op = parse_memory_op(line); op && op->kind == AccessKind::Read) current->loads = true;
            if (std::regex_search(line, match, call_expression())) current->calls.insert(match[3].str());
        }
        for (const char c : line) {
            if (c == '{' && ++depth == 1 && current) current->open = i;
            if (c == '}' && --depth == 0 && current) {
                current->close = i;
                found.push_back(*current);
                current.reset();
            }
        }
    }
    return found;
}

// A parameter access: ld.param or st.param of one or more registers.
struct ParamAccess {
    std::vector<std::string> registers;
    std::string parameter;
    int offset{0};
    int bits{0};
};

std::optional<ParamAccess> param_access(const std::string& line, bool load)
{
    static const std::regex loading(R"(^\s*ld\.param(?:\.v[24])?\.[bfsu](\d+)\s+(\{[^}]*\}|%[\w$]+)\s*,\s*\[\s*([\w$]+)\s*(?:\+\s*(\d+))?\s*\]\s*;)");
    static const std::regex storing(R"(^\s*st\.param(?:\.v[24])?\.[bfsu](\d+)\s+\[\s*([\w$]+)\s*(?:\+\s*(\d+))?\s*\]\s*,\s*(\{[^}]*\}|[^;{}]+?)\s*;)");
    std::smatch m;
    if (!std::regex_search(line, m, load ? loading : storing)) return std::nullopt;
    ParamAccess access;
    access.bits = std::stoi(m[1].str());
    auto values = m[load ? 2 : 4].str();
    access.parameter = m[load ? 3 : 2].str();
    const auto offset = m[load ? 4 : 3].str();
    access.offset = offset.empty() ? 0 : std::stoi(offset);
    std::replace_if(values.begin(), values.end(), [](char c) { return c == '{' || c == '}' || c == ','; }, ' ');
    std::istringstream input(values);
    for (std::string value; input >> value;) access.registers.push_back(value);
    return access;
}

// One call site: the callseq block from its '{' to its '}'.
struct Site {
    std::size_t first{0}, last{0};
    std::string callee;
};

std::vector<Site> call_sites(const Lines& lines, const Body& body)
{
    std::vector<Site> sites;
    std::vector<std::size_t> open;
    std::string callee;
    for (std::size_t i = body.open + 1; i < body.close; ++i) {
        const auto line = code_of(lines[i]);
        const auto trimmed = line.find_first_not_of(" \t");
        if (trimmed == std::string::npos) continue;
        std::smatch match;
        if (line.substr(trimmed) == "{") {
            open.push_back(i);
            callee.clear();
        } else if (line.substr(trimmed) == "}") {
            if (!open.empty() && !callee.empty()) sites.push_back({open.back(), i, callee});
            if (!open.empty()) open.pop_back();
            callee.clear();
        } else if (std::regex_search(line, match, call_expression())) {
            callee = match[3].str();
        }
    }
    return sites;
}

// Register names a line declares: base name and whether it is a <n> family.
std::vector<std::string> declared(const std::string& line)
{
    static const std::regex reg(R"(^\s*\.reg\s+\.\w+\s+([^;]+);)");
    std::smatch match;
    std::vector<std::string> out;
    if (!std::regex_search(line, match, reg)) return out;
    std::istringstream input(match[1].str());
    for (std::string item; std::getline(input, item, ',');) {
        const auto at = item.find('%');
        if (at == std::string::npos) continue;
        auto end = at + 1;
        while (end < item.size() && word_character(item[end])) ++end;
        out.push_back(item.substr(at + 1, end - at - 1) + (item.find('<') == std::string::npos ? "" : "<"));
    }
    return out;
}

class Copy {
public:
    Copy(const Lines& lines, const Body& callee, std::size_t id) : mark_("_i" + std::to_string(id) + "_")
    {
        static const std::regex label(R"(^\s*(\$[\w$]+)\s*:)");
        std::smatch match;
        for (std::size_t i = callee.open + 1; i < callee.close; ++i) {
            const auto line = code_of(lines[i]);
            if (line.find(".local") != std::string::npos || line.find("%SP") != std::string::npos) throw Refused("local variable");
            if (std::regex_search(line, match, label)) labels_.insert(match[1].str());
            for (const auto& name : declared(line)) {
                if (name.back() == '<') families_.insert(name.substr(0, name.size() - 1));
                else singles_.insert(name);
            }
        }
    }
    std::string label(const std::string& name) const { return "$L_" + mark_ + name; }
    // The register that carries a parameter's bytes. The names keep the first
    // letters of their class: the parsers of this pass know an address by %rd.
    std::string value(const std::string& parameter, int offset, int bits) const
    {
        return (bits == 64 ? "%rd" : "%r") + mark_ + "a" + parameter + "_" + std::to_string(offset);
    }
    // The line with the callee's registers and labels under names of this copy.
    std::string rename(const std::string& line) const
    {
        std::string out;
        for (std::size_t i = 0; i < line.size();) {
            const char c = line[i];
            if (c != '%' && !(c == '$' && (i == 0 || !word_character(line[i - 1])))) {
                out += c;
                ++i;
                continue;
            }
            auto end = i + 1;
            while (end < line.size() && word_character(line[end])) ++end;
            const auto token = line.substr(i, end - i);
            if (c == '$') {
                out += labels_.contains(token) ? label(token.substr(1)) : token;
            } else {
                const auto name = token.substr(1);
                auto digits = name.size();
                while (digits > 0 && std::isdigit(static_cast<unsigned char>(name[digits - 1]))) --digits;
                const auto family = name.substr(0, digits);
                if (end < line.size() && line[end] == '<' && families_.contains(name)) out += "%" + name + mark_;
                else if (singles_.contains(name)) out += "%" + name + mark_;
                else if (digits < name.size() && families_.contains(family)) out += "%" + family + mark_ + name.substr(digits);
                else out += token;
            }
            i = end;
        }
        return out;
    }

private:
    std::string mark_;
    std::set<std::string> labels_, families_, singles_;
};

struct Expansion {
    Lines registers, code;
};

Expansion expand(const Lines& lines, const Site& site, const Body& callee, std::size_t id)
{
    const Copy copy(lines, callee, id);
    std::map<std::string, std::string> argument;  // the callee's parameter -> its position
    Expansion out;
    std::map<std::pair<std::string, int>, int> passed;  // (position, offset) -> bits
    const auto declare = [&](const std::string& name, int bits) {
        if (bits != 16 && bits != 32 && bits != 64) throw Refused("parameter of " + std::to_string(bits) + " bits");
        out.registers.push_back("\t.reg .b" + std::to_string(bits) + " " + name + ";");
    };
    const auto move = [](int bits, const std::string& to, const std::string& from) {
        return "\tmov.b" + std::to_string(bits) + " " + to + ", " + from + ";";
    };
    // Parameter names, in the order of the callee's header.
    std::string header;
    for (std::size_t i = callee.begin; i <= callee.open; ++i) header += code_of(lines[i]) + "\n";
    static const std::regex parameter(R"(\.param\s+(?:\.align\s+\d+\s+)?\.\w+\s+([\w$]+))");
    std::string returned;
    const auto name_at = header.find(callee.name);
    for (std::sregex_iterator it(header.begin(), header.end(), parameter), end; it != end; ++it) {
        const auto name = (*it)[1].str();
        if (static_cast<std::size_t>(it->position()) < name_at) returned = name;
        else argument.emplace(name, std::to_string(argument.size()));
    }
    // The caller's side.
    std::map<std::string, std::string> actual;  // caller's .param name -> position
    std::string result;
    for (std::size_t i = site.first; i <= site.last; ++i) {
        const auto line = code_of(lines[i]);
        std::smatch match;
        if (!std::regex_search(line, match, call_expression())) continue;
        result = match[2].str();
        std::istringstream input(match[4].str());
        std::size_t position = 0;
        for (std::string item; std::getline(input, item, ',');) {
            std::string name;
            std::copy_if(item.begin(), item.end(), std::back_inserter(name), word_character);
            actual.emplace(name, std::to_string(position++));
        }
        if (position != argument.size()) throw Refused("argument count");
    }
    Lines after;
    std::set<std::string> awaited;  // the pieces of the result the caller reads
    for (std::size_t i = site.first + 1; i < site.last; ++i) {
        const auto line = code_of(lines[i]);
        if (const auto store = param_access(line, false)) {
            const auto found = actual.find(store->parameter);
            if (found == actual.end()) throw Refused("unknown argument");
            for (std::size_t k = 0; k < store->registers.size(); ++k) {
                const int offset = store->offset + static_cast<int>(k) * store->bits / 8;
                const auto name = copy.value(found->second, offset, store->bits);
                if (!passed.emplace(std::pair{found->second, offset}, store->bits).second) throw Refused("argument stored twice");
                declare(name, store->bits);
                out.code.push_back(move(store->bits, name, store->registers[k]));
            }
        } else if (const auto load = param_access(line, true)) {
            if (load->parameter != result) throw Refused("unknown result");
            for (std::size_t k = 0; k < load->registers.size(); ++k)
{
                const auto name = copy.value("r", load->offset + static_cast<int>(k) * load->bits / 8, load->bits);
                awaited.insert(name);
                after.push_back(move(load->bits, load->registers[k], name));
            }
        } else if (!line.empty() && line.find(".param") == std::string::npos && !std::regex_search(line, call_expression())) {
            out.code.push_back(lines[i]);  // the caller's own statement
        }
    }
    // The callee's side.
    static const std::regex leaving(R"(^\s*(@!?%[\w$]+\s+)?ret(\.uni)?\s*;)");
    std::set<std::string> results;
    for (std::size_t i = callee.open + 1; i < callee.close; ++i) {
        const auto line = code_of(lines[i]);
        std::smatch match;
        if (!declared(line).empty()) {
            out.registers.push_back(copy.rename(line));
        } else if (std::regex_search(line, match, leaving)) {
            out.code.push_back("\t" + copy.rename(match[1].str()) + "bra " + copy.label("end") + ";");
        } else if (const auto load = param_access(line, true); load && argument.contains(load->parameter)) {
            for (std::size_t k = 0; k < load->registers.size(); ++k) {
                const int offset = load->offset + static_cast<int>(k) * load->bits / 8;
                const auto found = passed.find({argument[load->parameter], offset});
                if (found == passed.end() || found->second != load->bits) throw Refused("parameter read in other pieces than it is passed");
                out.code.push_back(move(load->bits, copy.rename(load->registers[k]), copy.value(argument[load->parameter], offset, load->bits)));
            }
        } else if (const auto store = param_access(line, false); store && store->parameter == returned) {
            for (std::size_t k = 0; k < store->registers.size(); ++k) {
                const auto name = copy.value("r", store->offset + static_cast<int>(k) * store->bits / 8, store->bits);
                if (results.insert(name).second) declare(name, store->bits);
                out.code.push_back(move(store->bits, name, copy.rename(store->registers[k])));
            }
        } else {
            for (const auto& [name, position] : argument)
                if (names(line, name)) throw Refused("address of a parameter");
            out.code.push_back(copy.rename(lines[i]));
        }
    }
    if (!std::includes(results.begin(), results.end(), awaited.begin(), awaited.end())) throw Refused("result read in other pieces than it is returned");
    out.code.push_back(copy.label("end") + ":");
    out.code.insert(out.code.end(), after.begin(), after.end());
    return out;
}

// The lines of a function and of its prototypes.
void erase_function(Lines& lines, const std::string& name)
{
    static const std::regex head(R"(^\s*(?:\.(?:visible|weak|extern)\s+)*\.func\s+(?:\([^()]*\)\s*)?([A-Za-z_$][\w$]*))");
    Lines kept;
    int depth = 0;
    bool skipping = false;
    for (const auto& original : lines) {
        const auto line = code_of(original);
        std::smatch match;
        if (depth == 0 && !skipping && std::regex_search(line, match, head) && match[1].str() == name) skipping = true;
        const bool skipped = skipping;
        const int before = depth;
        for (const char c : line) depth += c == '{' ? 1 : c == '}' ? -1 : 0;
        if (skipping && depth == 0 && (before > 0 || line.find(';') != std::string::npos || line.find('}') != std::string::npos))
            skipping = false;
        if (!skipped) kept.push_back(original);
    }
    lines = std::move(kept);
}

}  // namespace

InlineResult inline_loading_functions(const std::string& ptx)
{
    InlineResult result{.ptx = ptx, .calls = 0, .kept = {}};
    if (ptx.find(".func") == std::string::npos) return result;
    Lines lines;
    std::istringstream input(ptx);
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    std::set<std::string> refused, inlined;
    constexpr std::size_t kMostCalls = 256;
    for (;;) {
        const auto all = bodies(lines);
        std::map<std::string, const Body*> functions;
        for (const auto& body : all)
            if (!body.entry && !body.name.starts_with("__hbfsim_") && !body.name.starts_with("__bpftime_")) functions[body.name] = &body;
        std::set<std::string> loading;
        for (bool grew = true; grew;) {
            grew = false;
            for (const auto& [name, body] : functions)
                if (!loading.contains(name) &&
                    (body->loads || std::any_of(body->calls.begin(), body->calls.end(), [&](const auto& c) { return loading.contains(c); })))
                    grew = loading.insert(name).second;
        }
        // The last call site first: the lines before it keep their numbers.
        bool changed = false;
        for (auto body = all.rbegin(); body != all.rend() && !changed; ++body) {
            if (!body->entry) continue;
            const auto sites = call_sites(lines, *body);
            for (auto site = sites.rbegin(); site != sites.rend(); ++site) {
                if (!loading.contains(site->callee) || refused.contains(site->callee)) continue;
                try {
                    if (result.calls >= kMostCalls) throw Refused("recursive or too many calls");
                    const auto expansion = expand(lines, *site, *functions.at(site->callee), result.calls + 1);
                    lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(site->first), lines.begin() + static_cast<std::ptrdiff_t>(site->last) + 1);
                    lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(site->first), expansion.code.begin(), expansion.code.end());
                    lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(body->open) + 1, expansion.registers.begin(), expansion.registers.end());
                    ++result.calls;
                    inlined.insert(site->callee);
                    changed = true;
                    break;  // line numbers moved
                } catch (const Refused& reason) {
                    refused.insert(site->callee);
                    result.kept.push_back(site->callee + ": " + reason.what());
                }
            }
        }
        if (!changed) break;
    }
    if (result.calls == 0) return result;
    // Functions that only the replaced calls used.
    for (bool dropped = true; dropped;) {
        dropped = false;
        for (const auto& body : bodies(lines)) {
            if (body.entry || !inlined.contains(body.name)) continue;
            auto others = lines;
            erase_function(others, body.name);
            if (std::any_of(others.begin(), others.end(), [&](const auto& l) { return names(code_of(l), body.name); })) continue;
            lines = std::move(others);
            dropped = true;
            break;
        }
    }
    std::string text;
    for (const auto& line : lines) text += line + "\n";
    result.ptx = std::move(text);
    return result;
}

}  // namespace hbfsim::ptx
