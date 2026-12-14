// SPDX-License-Identifier: MIT-0
// Minimal ONNX (protobuf) reader: just enough of ModelProto to pull weights
// (initializers, Constant nodes) and the node list out of an exported model,
// without libprotobuf or ONNX Runtime. Used by the Vulkan depth backend, which
// builds its own fixed network from the weights.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace refrakt::depthd::onnx {

struct Tensor {
  std::string name;
  std::vector<int64_t> dims;
  int32_t dtype = 0;  // TensorProto.DataType: 1 float, 6 int32, 7 int64, 10 float16
  std::vector<float> f;      // float / float16 data, converted to float
  std::vector<int64_t> i;    // int32 / int64 data
  size_t numel() const {
    size_t n = 1;
    for (int64_t d : dims) n *= size_t(d);
    return n;
  }
};

struct Attr {
  std::string name;
  float f = 0;
  int64_t i = 0;
  std::string s;
  std::vector<int64_t> ints;
  std::vector<float> floats;
  bool hasT = false;
  Tensor t;
};

struct Node {
  std::string name, op;
  std::vector<std::string> in, out;
  std::vector<Attr> attrs;
  const Attr* attr(const char* n) const {
    for (auto& a : attrs)
      if (a.name == n) return &a;
    return nullptr;
  }
};

struct Model {
  std::vector<Node> nodes;
  std::unordered_map<std::string, Tensor> inits;  // initializers + Constant outputs
  std::vector<std::pair<std::string, std::vector<int64_t>>> inputs, outputs;  // dims <= 0 = dynamic
  // Find a weight by exact name, else by name suffix (models exported with or
  // without a "net." / "model." prefix).
  const Tensor* find(const std::string& name) const;
  // Producer node of a value name, or nullptr.
  const Node* producer(const std::string& value) const;
  // First node whose name ends with `suffix` (exact op optional).
  const Node* nodeBySuffix(const std::string& suffix, const char* op = nullptr) const;
};

// Parse a whole .onnx file (external data is not supported). false + err on failure.
bool load(const std::string& path, Model& m, std::string& err);

}  // namespace refrakt::depthd::onnx
