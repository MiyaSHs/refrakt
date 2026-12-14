// SPDX-License-Identifier: MIT-0
#include <refrakt/cnum.h>
#include "json.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>

namespace refrakt::json {
namespace {

struct Parser {
    std::string_view t;
    size_t i = 0;
    std::string err;
    int depth = 0;

    void ws()
    {
        while (i < t.size()) {
            char c = t[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i;
            else if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {  // tolerate // comments
                while (i < t.size() && t[i] != '\n') ++i;
            } else break;
        }
    }
    bool fail(const char* m)
    {
        if (err.empty()) err = std::string(m) + " at offset " + std::to_string(i);
        return false;
    }
    bool lit(std::string_view w)
    {
        if (t.substr(i, w.size()) != w) return fail("bad literal");
        i += w.size();
        return true;
    }
    static void utf8(std::string& out, unsigned cp)
    {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(unsigned* v)
    {
        if (i + 4 > t.size()) return fail("short \\u escape");
        *v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = t[i++];
            *v <<= 4;
            if (c >= '0' && c <= '9') *v |= c - '0';
            else if (c >= 'a' && c <= 'f') *v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') *v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool str(std::string& out)
    {
        if (t[i] != '"') return fail("expected string");
        ++i;
        while (i < t.size()) {
            char c = t[i++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i >= t.size()) break;
            char e = t[i++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp;
                if (!hex4(&cp)) return false;
                if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u') {
                    i += 2;
                    unsigned lo;
                    if (!hex4(&lo)) return false;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(out, cp);
                break;
            }
            default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Value& v)
    {
        if (++depth > 64) return fail("nesting too deep");
        ws();
        if (i >= t.size()) return fail("unexpected end");
        bool ok = true;
        char c = t[i];
        if (c == '{') {
            v.type = Value::Object;
            ++i;
            ws();
            if (i < t.size() && t[i] == '}') { ++i; --depth; return true; }
            while (ok) {
                ws();
                std::string k;
                if (i >= t.size() || !str(k)) return fail("expected key");
                ws();
                if (i >= t.size() || t[i] != ':') return fail("expected ':'");
                ++i;
                Value child;
                if (!value(child)) return false;
                v.o.push_back(Member{std::move(k), std::move(child)});
                ws();
                if (i < t.size() && t[i] == ',') { ++i; ws(); if (i < t.size() && t[i] == '}') { ++i; break; } continue; }
                if (i < t.size() && t[i] == '}') { ++i; break; }
                return fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            v.type = Value::Array;
            ++i;
            ws();
            if (i < t.size() && t[i] == ']') { ++i; --depth; return true; }
            while (ok) {
                Value child;
                if (!value(child)) return false;
                v.a.push_back(std::move(child));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; ws(); if (i < t.size() && t[i] == ']') { ++i; break; } continue; }
                if (i < t.size() && t[i] == ']') { ++i; break; }
                return fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = Value::String;
            ok = str(v.s);
        } else if (c == 't') {
            v.type = Value::Bool; v.b = true; ok = lit("true");
        } else if (c == 'f') {
            v.type = Value::Bool; v.b = false; ok = lit("false");
        } else if (c == 'n') {
            v.type = Value::Null; ok = lit("null");
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            size_t s = i;
            if (t[i] == '-') ++i;
            while (i < t.size() && (std::isdigit(static_cast<unsigned char>(t[i])) || t[i] == '.' ||
                                    t[i] == 'e' || t[i] == 'E' || t[i] == '+' || t[i] == '-'))
                ++i;
            std::string num(t.substr(s, i - s));
            v.type = Value::Number;
            v.n = 0;
            if (parseDouble(num.c_str(), &v.n) != num.c_str() + num.size()) return fail("bad number");
        } else {
            return fail("unexpected character");
        }
        --depth;
        return ok;
    }
};

}  // namespace

const Value* Value::get(std::string_view key) const
{
    if (type != Object) return nullptr;
    for (const auto& [k, v] : o)
        if (k == key) return &v;
    return nullptr;
}

std::optional<Value> parse(std::string_view text, std::string* error)
{
    Parser p;
    p.t = text;
    Value v;
    if (!p.value(v)) {
        if (error) *error = p.err;
        return std::nullopt;
    }
    p.ws();
    if (p.i != text.size()) {
        if (error) *error = "trailing data at offset " + std::to_string(p.i);
        return std::nullopt;
    }
    return v;
}

std::string quote(std::string_view s)
{
    std::string o = "\"";
    for (char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += c;
            }
        }
    }
    return o + "\"";
}

}  // namespace refrakt::json
