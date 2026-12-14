// SPDX-License-Identifier: MIT-0
#include "onnx_lite.h"

#include <cstdio>
#include <cstring>

#include "depth_math.h"

namespace refrakt::depthd::onnx {

namespace {
// Protobuf wire reader over a byte range.
struct Reader {
  const uint8_t* p;
  const uint8_t* e;
  bool ok = true;
  bool more() const { return ok && p < e; }
  uint64_t varint() {
    uint64_t v = 0;
    for (int s = 0; s < 64; s += 7) {
      if (p >= e) {
        ok = false;
        return 0;
      }
      uint8_t b = *p++;
      v |= uint64_t(b & 0x7f) << s;
      if (!(b & 0x80)) return v;
    }
    ok = false;
    return 0;
  }
  // Returns field number, sets wire type.
  uint32_t tag(uint32_t& wt) {
    uint64_t t = varint();
    wt = uint32_t(t & 7);
    return uint32_t(t >> 3);
  }
  Reader sub() {
    uint64_t n = varint();
    if (!ok || n > uint64_t(e - p)) {
      ok = false;
      return {p, p, false};
    }
    Reader r{p, p + n};
    p += n;
    return r;
  }
  std::string str() {
    Reader r = sub();
    return std::string(reinterpret_cast<const char*>(r.p), size_t(r.e - r.p));
  }
  uint32_t fixed32() {
    if (e - p < 4) {
      ok = false;
      return 0;
    }
    uint32_t v;
    memcpy(&v, p, 4);
    p += 4;
    return v;
  }
  void skip(uint32_t wt) {
    switch (wt) {
      case 0: varint(); break;
      case 1: p + 8 <= e ? (void)(p += 8) : (void)(ok = false); break;
      case 2: sub(); break;
      case 5: p + 4 <= e ? (void)(p += 4) : (void)(ok = false); break;
      default: ok = false;
    }
  }
};

float f32(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

void parseTensor(Reader r, Tensor& t) {
  std::string raw;
  while (r.more()) {
    uint32_t wt, f = r.tag(wt);
    if (f == 1) {  // dims (packed or not)
      if (wt == 2) {
        Reader s = r.sub();
        while (s.more()) t.dims.push_back(int64_t(s.varint()));
      } else {
        t.dims.push_back(int64_t(r.varint()));
      }
    } else if (f == 2 && wt == 0) {
      t.dtype = int32_t(r.varint());
    } else if (f == 4) {  // float_data
      if (wt == 2) {
        Reader s = r.sub();
        while (s.more()) t.f.push_back(f32(s.fixed32()));
      } else {
        t.f.push_back(f32(r.fixed32()));
      }
    } else if (f == 5 || f == 7) {  // int32_data / int64_data (varints)
      if (wt == 2) {
        Reader s = r.sub();
        while (s.more()) t.i.push_back(int64_t(s.varint()));
      } else {
        t.i.push_back(int64_t(r.varint()));
      }
    } else if (f == 8 && wt == 2) {
      t.name = r.str();
    } else if (f == 9 && wt == 2) {
      raw = r.str();
    } else {
      r.skip(wt);
    }
  }
  if (!raw.empty()) {
    const size_t n = t.numel();
    if (t.dtype == 1 && raw.size() >= n * 4) {
      t.f.resize(n);
      memcpy(t.f.data(), raw.data(), n * 4);
    } else if (t.dtype == 10 && raw.size() >= n * 2) {
      t.f.resize(n);
      for (size_t k = 0; k < n; ++k) {
        uint16_t h;
        memcpy(&h, raw.data() + k * 2, 2);
        t.f[k] = halfToFloat(h);
      }
    } else if (t.dtype == 7 && raw.size() >= n * 8) {
      t.i.resize(n);
      memcpy(t.i.data(), raw.data(), n * 8);
    } else if (t.dtype == 6 && raw.size() >= n * 4) {
      t.i.resize(n);
      for (size_t k = 0; k < n; ++k) {
        int32_t v;
        memcpy(&v, raw.data() + k * 4, 4);
        t.i[k] = v;
      }
    }
  }
}

void parseAttr(Reader r, Attr& a) {
  while (r.more()) {
    uint32_t wt, f = r.tag(wt);
    if (f == 1 && wt == 2) a.name = r.str();
    else if (f == 2 && wt == 5) a.f = f32(r.fixed32());
    else if (f == 3 && wt == 0) a.i = int64_t(r.varint());
    else if (f == 4 && wt == 2) a.s = r.str();
    else if (f == 5 && wt == 2) {
      a.hasT = true;
      parseTensor(r.sub(), a.t);
    } else if (f == 7) {
      if (wt == 2) {
        Reader s = r.sub();
        while (s.more()) a.floats.push_back(f32(s.fixed32()));
      } else {
        a.floats.push_back(f32(r.fixed32()));
      }
    } else if (f == 8) {
      if (wt == 2) {
        Reader s = r.sub();
        while (s.more()) a.ints.push_back(int64_t(s.varint()));
      } else {
        a.ints.push_back(int64_t(r.varint()));
      }
    } else {
      r.skip(wt);
    }
  }
}

void parseNode(Reader r, Node& n) {
  while (r.more()) {
    uint32_t wt, f = r.tag(wt);
    if (f == 1 && wt == 2) n.in.push_back(r.str());
    else if (f == 2 && wt == 2) n.out.push_back(r.str());
    else if (f == 3 && wt == 2) n.name = r.str();
    else if (f == 4 && wt == 2) n.op = r.str();
    else if (f == 5 && wt == 2) {
      n.attrs.emplace_back();
      parseAttr(r.sub(), n.attrs.back());
    } else {
      r.skip(wt);
    }
  }
}

// ValueInfoProto -> name + dims (TypeProto.tensor_type.shape.dim.dim_value).
void parseValueInfo(Reader r, std::pair<std::string, std::vector<int64_t>>& v) {
  while (r.more()) {
    uint32_t wt, f = r.tag(wt);
    if (f == 1 && wt == 2) {
      v.first = r.str();
    } else if (f == 2 && wt == 2) {  // TypeProto
      Reader tp = r.sub();
      while (tp.more()) {
        uint32_t w2, f2 = tp.tag(w2);
        if (f2 == 1 && w2 == 2) {  // tensor_type
          Reader tt = tp.sub();
          while (tt.more()) {
            uint32_t w3, f3 = tt.tag(w3);
            if (f3 == 2 && w3 == 2) {  // shape
              Reader sh = tt.sub();
              while (sh.more()) {
                uint32_t w4, f4 = sh.tag(w4);
                if (f4 == 1 && w4 == 2) {  // dim
                  Reader d = sh.sub();
                  int64_t val = -1;
                  while (d.more()) {
                    uint32_t w5, f5 = d.tag(w5);
                    if (f5 == 1 && w5 == 0) val = int64_t(d.varint());
                    else d.skip(w5);
                  }
                  v.second.push_back(val);
                } else {
                  sh.skip(w4);
                }
              }
            } else {
              tt.skip(w3);
            }
          }
        } else {
          tp.skip(w2);
        }
      }
    } else {
      r.skip(wt);
    }
  }
}
}  // namespace

const Tensor* Model::find(const std::string& name) const {
  auto it = inits.find(name);
  if (it != inits.end()) return &it->second;
  for (auto& [k, v] : inits)
    if (k.size() > name.size() && k.compare(k.size() - name.size(), name.size(), name) == 0 &&
        (k[k.size() - name.size() - 1] == '.' || k[k.size() - name.size() - 1] == '/'))
      return &v;
  return nullptr;
}

const Node* Model::producer(const std::string& value) const {
  for (auto& n : nodes)
    for (auto& o : n.out)
      if (o == value) return &n;
  return nullptr;
}

const Node* Model::nodeBySuffix(const std::string& suffix, const char* op) const {
  for (auto& n : nodes)
    if (n.name.size() >= suffix.size() && n.name.compare(n.name.size() - suffix.size(), suffix.size(), suffix) == 0 &&
        (!op || n.op == op))
      return &n;
  return nullptr;
}

bool load(const std::string& path, Model& m, std::string& err) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) {
    err = "cannot open " + path;
    return false;
  }
  std::vector<uint8_t> buf;
  fseek(fp, 0, SEEK_END);
  long sz = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  if (sz > 0) {
    buf.resize(size_t(sz));
    if (fread(buf.data(), 1, buf.size(), fp) != buf.size()) buf.clear();
  }
  fclose(fp);
  if (buf.empty()) {
    err = "cannot read " + path;
    return false;
  }
  Reader r{buf.data(), buf.data() + buf.size()};
  bool graph = false;
  while (r.more()) {
    uint32_t wt, f = r.tag(wt);
    if (f == 7 && wt == 2) {
      graph = true;
      Reader g = r.sub();
      while (g.more()) {
        uint32_t w2, f2 = g.tag(w2);
        if (f2 == 1 && w2 == 2) {
          m.nodes.emplace_back();
          parseNode(g.sub(), m.nodes.back());
        } else if (f2 == 5 && w2 == 2) {
          Tensor t;
          parseTensor(g.sub(), t);
          std::string n = t.name;
          m.inits[n] = std::move(t);
        } else if ((f2 == 11 || f2 == 12) && w2 == 2) {
          std::pair<std::string, std::vector<int64_t>> v;
          parseValueInfo(g.sub(), v);
          (f2 == 11 ? m.inputs : m.outputs).push_back(std::move(v));
        } else {
          g.skip(w2);
        }
      }
      if (!g.ok) r.ok = false;
    } else {
      r.skip(wt);
    }
  }
  if (!r.ok || !graph) {
    err = "malformed ONNX file " + path;
    return false;
  }
  // Constant nodes -> named tensors.
  for (auto& n : m.nodes)
    if (n.op == "Constant" && !n.out.empty())
      if (const Attr* a = n.attr("value"); a && a->hasT) {
        Tensor t = a->t;
        t.name = n.out[0];
        m.inits[t.name] = std::move(t);
      }
  // Initializers listed as graph inputs (old exporters) are not real inputs.
  std::vector<std::pair<std::string, std::vector<int64_t>>> realIn;
  for (auto& i : m.inputs)
    if (!m.inits.count(i.first)) realIn.push_back(i);
  m.inputs = std::move(realIn);
  return true;
}

}  // namespace refrakt::depthd::onnx
