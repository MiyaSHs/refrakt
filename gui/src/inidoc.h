// SPDX-License-Identifier: MIT-0
// Comment-preserving INI document used by refrakt-panel to edit refrakt.ini and
// preset files. Pure C++ (no Qt) so it can be unit tested without a display.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::panel {

std::string trim(std::string_view s);
std::vector<std::string> splitList(std::string_view v);   // comma/space separated
std::string joinList(const std::vector<std::string>& v);  // "a, b, c"

class IniDoc {
public:
    IniDoc() = default;
    explicit IniDoc(std::string_view text) { parse(text); }

    void parse(std::string_view text);
    std::string text() const;  // always ends with '\n' unless empty

    // Value with inline comments (" ;" / " #") stripped and trimmed.
    std::optional<std::string> get(std::string_view section, std::string_view key) const;
    std::string get(std::string_view section, std::string_view key, std::string_view def) const;
    bool getBool(std::string_view section, std::string_view key, bool def) const;

    // Replace the value in place (keeps the inline comment), or append the key at
    // the end of the section, or append a new section.
    void set(std::string_view section, std::string_view key, std::string_view value);
    bool remove(std::string_view section, std::string_view key);
    bool removeSection(std::string_view section);

    std::vector<std::string> sections() const;  // in file order, without duplicates
    std::vector<std::string> keys(std::string_view section) const;
    bool hasSection(std::string_view section) const;

private:
    struct Line {
        std::string raw;
        enum Kind { Blank, Comment, Section, KeyValue, Other } kind = Other;
        std::string section;  // section this line belongs to (or names for Section)
        std::string key;      // KeyValue only
    };
    static Line classify(std::string raw, const std::string& current);
    // Index of the last line belonging to the last occurrence of `section`; -1 if none.
    int sectionEnd(std::string_view section) const;
    std::vector<Line> lines_;
};

}  // namespace refrakt::panel
