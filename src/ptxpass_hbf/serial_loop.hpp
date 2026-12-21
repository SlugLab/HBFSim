#pragma once

#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace hbfsim::ptx::serial_loop {

// Recognize a straight-line loop of integer loads. Track only values derived
// from the immediately previous load. A second traversal checks the backedge,
// including any register overwrites after the last load. Reject unfamiliar
// arithmetic, control flow and side effects instead of guessing dependence.
struct Instruction {
    std::size_t line;
    std::string destination;
    std::vector<std::string> sources;
    bool load;
};

inline std::set<std::size_t> prove(const std::vector<Instruction>& body)
{
    std::set<std::size_t> loads;
    std::set<std::string> dependent;
    unsigned distance = 0;
    for (int pass = 0; pass != 2; ++pass) {
        for (const auto& op : body) {
            bool uses = false;
            for (const auto& reg : op.sources) uses |= dependent.contains(reg);
            if (op.load) {
                if (!loads.empty() && (!uses || distance > 16)) return {};
                loads.insert(op.line);
                dependent = {op.destination};
                distance = 0;
            } else {
                ++distance;
                dependent.erase(op.destination);
                if (uses) dependent.insert(op.destination);
            }
        }
    }
    return loads;
}

// Line numbers identify sites even if two branches contain equal text.
// A different load on the executed path vetoes the entire warp at exit.
inline std::map<std::string, std::set<std::size_t>> find(const std::string& ptx)
{
    std::map<std::string, std::set<std::size_t>> result;
    if (ptx.find("ld.global.") == std::string::npos || ptx.find("cp.async") != std::string::npos ||
        ptx.find("/*") != std::string::npos) return result;
    static const std::regex entry(R"(\.entry\s+([\w$]+))");
    static const std::regex label(R"(^\s*([\w$]+):\s*$)");
    static const std::regex branch(R"(^\s*(@!?%[\w$]+\s+)?bra(?:\.uni)?\s+([\w$]+);\s*$)");
    static const std::regex load(R"(^\s*ld\.global\.[usb](?:32|64)\s+(%[\w$]+),\s*\[(%[\w$]+)\];\s*$)");
    static const std::regex arithmetic(
        R"(^\s*(?:add|sub|and|or|xor|mul|shl|shr|mov|cvt|setp)(?:\.\w+)+\s+(%[\w$]+),\s*([^;]+);\s*$)");
    static const std::regex reg(R"(%[\w$]+)");
    std::string name, head, line;
    std::vector<Instruction> body;
    std::set<std::string> ambiguous;
    bool exit_branch = false;
    std::istringstream input(ptx);
    std::size_t n = 0;
    while (std::getline(input, line)) {
        ++n;
        if (const auto pos = line.find("//"); pos != std::string::npos) line.resize(pos);
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::smatch m;
        if (std::regex_search(line, m, entry)) {
            name = m[1];
            head.clear();
        } else if (line.find('}') != std::string::npos) {
            name.clear();
            head.clear();
        } else if (!name.empty() && std::regex_match(line, m, label)) {
            head = m[1];
            body.clear();
            exit_branch = false;
        } else if (!head.empty()) {
            if (std::regex_match(line, m, branch)) {
                if (m[2] == head) {
                    if (auto loads = prove(body); !loads.empty()) {
                        if (result.contains(name)) ambiguous.insert(name);
                        result[name] = std::move(loads);
                    }
                } else if (!exit_branch && m[1].matched) {
                    exit_branch = true;
                    continue;
                }
            } else if (!exit_branch && std::regex_match(line, m, load)) {
                body.push_back({n, m[1], {m[2]}, true});
                continue;
            } else if (!exit_branch && std::regex_match(line, m, arithmetic)) {
                const auto operands = m[2].str();
                Instruction op{n, m[1], {}, false};
                for (std::sregex_iterator it(operands.begin(), operands.end(), reg), end; it != end; ++it)
                    op.sources.push_back(it->str());
                body.push_back(std::move(op));
                continue;
            }
            head.clear();
        }
    }
    for (const auto& multiple : ambiguous) result.erase(multiple);
    return result;
}

}  // namespace hbfsim::ptx::serial_loop
