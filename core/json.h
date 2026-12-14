// SPDX-License-Identifier: MIT-0
// Minimal JSON reader (own implementation) for effects.json and friends.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::json {

struct Member;

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Value> a;
    std::vector<Member> o;  // keeps declaration order

    const Value* get(std::string_view key) const;
    bool isBool() const { return type == Bool; }
    bool isNum() const { return type == Number; }
    bool isStr() const { return type == String; }
    bool isArr() const { return type == Array; }
    bool isObj() const { return type == Object; }
};

struct Member {
    std::string first;
    Value second;
};

// Parses a full document. On failure returns nullopt and sets `error`.
std::optional<Value> parse(std::string_view text, std::string* error = nullptr);

// Writer helper: JSON string literal with escaping.
std::string quote(std::string_view s);

}  // namespace refrakt::json
