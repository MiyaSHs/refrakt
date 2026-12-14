// SPDX-License-Identifier: MIT-0
#include "inidoc.h"

#include <algorithm>
#include <cctype>

namespace refrakt::panel {

std::string trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::vector<std::string> splitList(std::string_view v) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : v) {
        if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) out.push_back(std::move(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

std::string joinList(const std::vector<std::string>& v) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ", ";
        out += v[i];
    }
    return out;
}

// Position where the inline comment starts (" ;" or " #"), npos if none.
static size_t inlineCommentPos(std::string_view s) {
    for (size_t i = 1; i < s.size(); ++i)
        if ((s[i] == ';' || s[i] == '#') && std::isspace(static_cast<unsigned char>(s[i - 1])))
            return i;
    return std::string_view::npos;
}

IniDoc::Line IniDoc::classify(std::string raw, const std::string& current) {
    Line l;
    std::string t = trim(raw);
    l.raw = std::move(raw);
    l.section = current;
    if (t.empty()) {
        l.kind = Line::Blank;
    } else if (t[0] == ';' || t[0] == '#') {
        l.kind = Line::Comment;
    } else if (t[0] == '[') {
        size_t close = t.find(']');
        if (close != std::string::npos) {
            l.kind = Line::Section;
            l.section = trim(std::string_view(t).substr(1, close - 1));
        }
    } else {
        size_t eq = t.find('=');
        if (eq != std::string::npos) {
            l.kind = Line::KeyValue;
            l.key = trim(std::string_view(t).substr(0, eq));
        }
    }
    return l;
}

void IniDoc::parse(std::string_view text) {
    lines_.clear();
    std::string current;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        std::string_view ln = text.substr(pos, nl == std::string_view::npos ? text.size() - pos : nl - pos);
        if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
        Line l = classify(std::string(ln), current);
        if (l.kind == Line::Section) current = l.section;
        lines_.push_back(std::move(l));
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
}

std::string IniDoc::text() const {
    std::string out;
    for (const auto& l : lines_) {
        out += l.raw;
        out += '\n';
    }
    return out;
}

std::optional<std::string> IniDoc::get(std::string_view section, std::string_view key) const {
    std::optional<std::string> result;  // last occurrence wins, like the core parser
    for (const auto& l : lines_) {
        if (l.kind != Line::KeyValue || l.section != section || l.key != key) continue;
        std::string_view r = l.raw;
        size_t eq = r.find('=');
        std::string_view v = r.substr(eq + 1);
        size_t c = inlineCommentPos(v);
        if (c != std::string_view::npos) v = v.substr(0, c);
        result = trim(v);
    }
    return result;
}

std::string IniDoc::get(std::string_view section, std::string_view key, std::string_view def) const {
    auto v = get(section, key);
    return v ? *v : std::string(def);
}

bool IniDoc::getBool(std::string_view section, std::string_view key, bool def) const {
    auto v = get(section, key);
    if (!v) return def;
    std::string s = *v;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
    if (s == "false" || s == "0" || s == "no" || s == "off") return false;
    return def;
}

int IniDoc::sectionEnd(std::string_view section) const {
    int header = -1;
    for (int i = 0; i < static_cast<int>(lines_.size()); ++i)
        if (lines_[i].kind == Line::Section && lines_[i].section == section) header = i;
    if (header < 0) return -1;
    int last = header;
    for (int i = header + 1; i < static_cast<int>(lines_.size()); ++i) {
        if (lines_[i].kind == Line::Section) break;
        if (lines_[i].kind != Line::Blank) last = i;
    }
    return last;
}

void IniDoc::set(std::string_view section, std::string_view key, std::string_view value) {
    // Replace the last occurrence in place.
    for (int i = static_cast<int>(lines_.size()) - 1; i >= 0; --i) {
        Line& l = lines_[i];
        if (l.kind != Line::KeyValue || l.section != section || l.key != key) continue;
        size_t eq = l.raw.find('=');
        std::string_view rest = std::string_view(l.raw).substr(eq + 1);
        size_t c = inlineCommentPos(rest);
        std::string comment;
        if (c != std::string_view::npos) {
            // keep the whitespace run before the comment for alignment
            size_t ws = c;
            while (ws > 0 && std::isspace(static_cast<unsigned char>(rest[ws - 1]))) --ws;
            comment = std::string(rest.substr(ws));
        }
        std::string prefix = l.raw.substr(0, eq);
        // normalise "key=" to "key = "
        std::string head = trim(prefix);
        size_t indent = l.raw.find_first_not_of(" \t");
        l.raw = std::string(indent == std::string::npos ? 0 : indent, ' ') + head + " = " +
                std::string(value) + comment;
        return;
    }
    Line nl;
    nl.kind = Line::KeyValue;
    nl.section = std::string(section);
    nl.key = std::string(key);
    nl.raw = std::string(key) + " = " + std::string(value);

    int end = sectionEnd(section);
    if (end < 0 && section.empty()) {
        // Keys before any section header (rare). Insert at top.
        lines_.insert(lines_.begin(), std::move(nl));
        return;
    }
    if (end < 0) {
        if (!lines_.empty() && lines_.back().kind != Line::Blank) {
            Line b;
            b.kind = Line::Blank;
            b.section = lines_.back().section;
            lines_.push_back(b);
        }
        Line h;
        h.kind = Line::Section;
        h.section = std::string(section);
        h.raw = "[" + std::string(section) + "]";
        lines_.push_back(std::move(h));
        lines_.push_back(std::move(nl));
        return;
    }
    lines_.insert(lines_.begin() + end + 1, std::move(nl));
}

bool IniDoc::remove(std::string_view section, std::string_view key) {
    auto it = std::remove_if(lines_.begin(), lines_.end(), [&](const Line& l) {
        return l.kind == Line::KeyValue && l.section == section && l.key == key;
    });
    bool any = it != lines_.end();
    lines_.erase(it, lines_.end());
    return any;
}

bool IniDoc::removeSection(std::string_view section) {
    bool any = false;
    std::vector<Line> out;
    out.reserve(lines_.size());
    for (size_t i = 0; i < lines_.size(); ++i) {
        const Line& l = lines_[i];
        bool inSection = l.section == section && !(section.empty());
        if (inSection) {
            any = true;
            continue;
        }
        out.push_back(l);
    }
    // collapse doubled blank lines left behind
    std::vector<Line> clean;
    for (auto& l : out) {
        if (l.kind == Line::Blank && !clean.empty() && clean.back().kind == Line::Blank) continue;
        clean.push_back(std::move(l));
    }
    while (!clean.empty() && clean.back().kind == Line::Blank) clean.pop_back();
    if (any) lines_ = std::move(clean);
    return any;
}

std::vector<std::string> IniDoc::sections() const {
    std::vector<std::string> out;
    for (const auto& l : lines_)
        if (l.kind == Line::Section && std::find(out.begin(), out.end(), l.section) == out.end())
            out.push_back(l.section);
    return out;
}

std::vector<std::string> IniDoc::keys(std::string_view section) const {
    std::vector<std::string> out;
    for (const auto& l : lines_)
        if (l.kind == Line::KeyValue && l.section == section &&
            std::find(out.begin(), out.end(), l.key) == out.end())
            out.push_back(l.key);
    return out;
}

bool IniDoc::hasSection(std::string_view section) const {
    for (const auto& l : lines_)
        if (l.kind == Line::Section && l.section == section) return true;
    return false;
}

}  // namespace refrakt::panel
