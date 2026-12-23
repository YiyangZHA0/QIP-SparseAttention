"""Build the pinned CPU simulator and a faster variant inside this project's .venv.

Run .venv/bin/python scripts/build_qip.py from the project. Requires PyTorch
and a C++17 compiler. No OpenMP: the upstream RNG is global. Import torch
before either extension. Both qip() functions modify the tensor in place.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig

from local_build import ROOT, BUILD, check_venv

check_venv()

import torch
from torch.utils.cpp_extension import include_paths, library_paths

REF = ROOT / "reference/qip_cvpr24"
# qip_cvpr24 6cddc89e0cc343dd4f650fc5bf965025539cd985
SOURCE_SHA256 = "f0b2523f3d20431e79630ada03c736ae8b355df04f2c04968221347e5a68cfd1"

# The sum is the squared modulus of a normalized geometric series.
# Reduce both sine arguments modulo pi before evaluating. The signs disappear
# on squaring. At an exact phase grid point the removable singularity is one.
PROBABILITY = """
  double delta = phi - static_cast<double>(idx) / num_states;
  delta -= std::nearbyint(delta);
  if (delta == 0.0) return 1.0;
  double scaled = num_states * delta;
  scaled -= std::nearbyint(scaled);
  const double ratio = std::sin(M_PI * scaled) /
                       (num_states * std::sin(M_PI * delta));
  return std::min(1.0, ratio * ratio);
"""

# The original file #defines float as double, so alias float32 beforehand.
TENSOR_LOOP = """
  TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat32 &&
              x.is_contiguous() && !x.is_neg(),
              "qip expects a contiguous CPU float32 tensor without a negative bit");
  TORCH_CHECK(!x.requires_grad(), "pass a detached input to this in-place simulator");
  TORCH_CHECK(num_qubits >= 1 && num_qubits <= 30, "expected 1 <= t <= 30");
  TORCH_CHECK(sample_times >= 0 && sample_times <= (INT_MAX / 10 - 1) / 2,
              "invalid sample_times");
  TORCH_CHECK(!strcmp(out_mode, "mode") || !strcmp(out_mode, "avg"),
              "expected mode or avg");
  auto* data = x.data_ptr<QipFloat32>();
  const int64_t n = x.numel();
  for (int64_t i = 0; i < n; ++i)
    TORCH_CHECK(std::isfinite(data[i]), "expected finite inner products");
  x.unsafeGetTensorImpl()->bump_version();
  for (int64_t i = 0; i < n; ++i)
    data[i] = FastSampleQPE(num_qubits, data[i], sample_times, false, out_mode);
  return x;
"""


def patched(source):
    source = source.replace("#define float double", "using QipFloat32 = float;\n#define float double")
    for signature, body in [("float ComputeProbHand(", PROBABILITY),
                            ("torch::Tensor FastSampleQPETensor(", TENSOR_LOOP)]:
        start = source.index("{", source.index(signature)) + 1
        end = source.index("\n}", start)
        source = source[:start] + body + source[end:]
    return source


def compile_module(name, cpp):
    extension = name + sysconfig.get_config_var("EXT_SUFFIX")
    output = BUILD / extension
    compiler = os.environ.get("CXX", "clang++" if sys.platform == "darwin" else "c++")
    cmd = [compiler, "-std=c++17", "-O3", "-shared", "-fPIC",
           f"-DTORCH_EXTENSION_NAME={name}", "-Wno-unknown-pragmas",
           f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"]
    if sys.platform == "darwin":
        cmd += ["-Wno-writable-strings", "-undefined", "dynamic_lookup"]
    for path in [sysconfig.get_path("include"), *include_paths()]:
        cmd.append(f"-I{path}")
    cmd += [str(cpp), "-o", str(output)]
    for path in library_paths():
        cmd += [f"-L{path}", f"-Wl,-rpath,{path}"]
    cmd += ["-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python"]
    print("Compiling", name, flush=True)
    subprocess.run(cmd, check=True, cwd=BUILD)


def main():
    source = (REF / "src/torch_qip.cpp").read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        sys.exit("Unexpected upstream source; check the pinned revision before patching")
    BUILD.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REF / "LICENSE", BUILD / "LICENSE")
    license_comment = "/*\n" + (BUILD / "LICENSE").read_text() + "\n*/\n"
    for name, code in [("torch_qip_fast", patched(source.decode())), ("torch_qip", source.decode())]:
        cpp = BUILD / (name + ".cpp")
        cpp.write_text(license_comment + code)
        compile_module(name, cpp)


if __name__ == "__main__":
    main()
