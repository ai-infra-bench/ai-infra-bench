"""Compile only the four SM90 D256 forward variants needed for the experiment."""
import os
import sys
from pathlib import Path
from torch.utils.cpp_extension import load

src = Path(sys.argv[1]).resolve() / "hopper"
build = Path(sys.argv[2]).resolve()
build.mkdir(exist_ok=True)
disable = "BACKWARD SPLIT PAGEDKV APPENDKV LOCAL SOFTCAP FP16 CLUSTER HDIM64 HDIM96 HDIM128 HDIM192 SM8x HDIMDIFF64 HDIMDIFF192"
flags = ["-DFLASHATTENTION_DISABLE_" + opt for opt in disable.split()]
flags += ["-DFLASHATTENTION_VARLEN_ONLY", "-DNDEBUG"]
files = ["flash_api.cpp", "flash_prepare_scheduler.cu"]
files += [f"instantiations/flash_fwd_hdim256_{dtype}{pack}_sm90.cu"
          for dtype in ["bf16", "e4m3"] for pack in ["", "_packgqa"]]
os.environ["MAX_JOBS"] = "3"
load(name="flash_attn_3_cuda", build_directory=str(build),
     sources=[str(src / f) for f in files],
     extra_include_paths=[str(src), str(src.parent / "csrc/cutlass/include")],
     extra_cflags=["-O2", *flags],
     extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_90a", "--threads=1",
                       "--resource-usage", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                       "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", *flags],
     verbose=True)
