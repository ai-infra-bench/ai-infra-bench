import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path("/workspace/llama.cpp")
HEX = ROOT / "ggml/src/ggml-hexagon"
SCRIPTS = ROOT / "scripts/snapdragon"
RESOLVER = HEX / "toolchain.py"
MANIFEST_PATH = HEX / "toolchain.json"


def run(args, *, cwd=ROOT, env=None, ok=True):
    result = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True, timeout=90)
    if ok and result.returncode:
        raise AssertionError(f"{args} failed ({result.returncode}): {result.stdout}\n{result.stderr}")
    if not ok and result.returncode == 0:
        raise AssertionError(f"{args} unexpectedly succeeded")
    return result


def main():
    assert RESOLVER.is_file() and os.access(RESOLVER, os.X_OK)
    data = json.loads(MANIFEST_PATH.read_text())
    assert data["schema_version"] == 1
    for target in ("android", "linux"):
        image = data["targets"][target]["image"]
        assert re.fullmatch(r".+@sha256:[0-9a-f]{64}", image), image
        assert run(["python3", str(RESOLVER), "image", "--target", target]).stdout.strip() == image
        assert run(["python3", str(RESOLVER), "image", "--target", target, "--version", "v-test"]).stdout.strip().endswith(":v-test")
    run(["python3", str(RESOLVER), "show"])
    run(["python3", str(RESOLVER), "image", "--target", "windows"], ok=False)
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        manifest = temp / "toolchain.json"
        manifest.write_text(json.dumps(data))
        run(["python3", str(RESOLVER), "show", "--manifest", str(manifest)])
        corrupt = dict(data, schema_version=99)
        manifest.write_text(json.dumps(corrupt))
        run(["python3", str(RESOLVER), "show", "--manifest", str(manifest)], ok=False)

        sdk, ndk = temp / "sdk", temp / "ndk"
        tools_version = data["hexagon"]["tools_version"]
        ndk_major = data["targets"]["android"]["ndk_major"]
        (sdk / f"tools/HEXAGON_Tools/{tools_version}/Tools/bin").mkdir(parents=True)
        tools = sdk / f"tools/HEXAGON_Tools/{tools_version}"
        compiler = tools / "Tools/bin/hexagon-clang"
        compiler.write_text(f"#!/bin/sh\nprintf 'Hexagon Clang version {tools_version}\\n'\n")
        compiler.chmod(0o755)
        (sdk / "hexagon_sdk.json").write_text(json.dumps({"root": {"info": {"build": data["hexagon"]["sdk_builds"][0]}, "tools": {"info": [{"name": "Hexagon Tools", "build": tools_version, "path": f"tools/HEXAGON_Tools/{tools_version}"}]}}}))
        (ndk / "build/cmake").mkdir(parents=True)
        (ndk / "build/cmake/android.toolchain.cmake").touch()
        (ndk / "source.properties").write_text(f"Pkg.Revision = {ndk_major}.0.0\n")
        run(["python3", str(RESOLVER), "validate", "--target", "android", "--sdk-root", str(sdk), "--tools-root", str(tools), "--ndk-root", str(ndk)])
        (sdk / "hexagon_sdk.json").write_text(json.dumps({"root": {"info": {"build": "1.0.0.0"}, "tools": {"info": []}}}))
        run(["python3", str(RESOLVER), "validate", "--target", "linux", "--sdk-root", str(sdk), "--tools-root", str(tools)], ok=False)
        (sdk / "hexagon_sdk.json").write_text(json.dumps({"root": {"info": {"build": data["hexagon"]["sdk_builds"][0]}, "tools": {"info": []}}}))
        (ndk / "source.properties").write_text(f"Pkg.Revision = {ndk_major + 1}.0.0\n")
        run(["python3", str(RESOLVER), "validate", "--target", "android", "--sdk-root", str(sdk), "--tools-root", str(tools), "--ndk-root", str(ndk)], ok=False)

    # CMake must configure OpenCL-only and stub modes without any SDK installed.
    for name, flags in (("opencl-only", ["-DGGML_HEXAGON=OFF", "-DGGML_OPENCL=ON"]), ("hex-stub", ["-DGGML_HEXAGON=ON", "-DGGML_HEXAGON_STUB=ON"])):
        build = Path(tempfile.mkdtemp(prefix=f"hex-{name}-"))
        run(["cmake", "-S", str(ROOT), "-B", str(build), "-DGGML_OPENMP=OFF", *flags])
    missing = run(["cmake", "-S", str(ROOT), "-B", tempfile.mkdtemp(prefix="hex-missing-sdk-"), "-DGGML_HEXAGON=ON", "-DGGML_OPENCL=OFF", "-DHEXAGON_SDK_ROOT=/missing"], ok=False)
    assert "Hexagon" in missing.stderr or "HEXAGON" in missing.stderr

    # A fake docker stops before compilation while exposing build.py's selected
    # image and CMake flags. It never reads a container registry or SDK.
    with tempfile.TemporaryDirectory() as temporary:
        fake_docker = Path(temporary) / "docker"
        fake_docker.write_text("#!/bin/sh\nexit 73\n")
        fake_docker.chmod(0o755)
        env = dict(os.environ, PATH=f"{temporary}:{os.environ['PATH']}")
        for target, profile in (("adb", "android"), ("linux", "linux"), ("lnx", "linux"), ("ubuntu", "linux")):
            result = run(["python3", str(SCRIPTS / "build.py"), "--target", target], env=env, ok=False)
            assert data["targets"][profile]["image"] in result.stderr, result.stderr
        result = run(["python3", str(SCRIPTS / "build.py"), "--target", "adb", "--toolchain-version", "v-test", "--toolchain-url", "example.test/toolchains"], env=env, ok=False)
        assert "example.test/toolchains/arm64-android:v-test" in result.stderr, result.stderr
        result = run(["python3", str(SCRIPTS / "build.py"), "--target", "adb", "--opencl-only"], env=env, ok=False)
        assert "-DGGML_HEXAGON=OFF" in result.stderr and "-DGGML_OPENCL=ON" in result.stderr
        result = run(["python3", str(SCRIPTS / "build.py"), "--target", "adb", "--stub", "--hex-only"], env=env, ok=False)
        assert "-DGGML_HEXAGON_STUB=ON" in result.stderr and "-DGGML_OPENCL=OFF" in result.stderr
    for script in ("build.py", "setup-sdk.py"):
        run(["python3", str(SCRIPTS / script), "--help"])
    sdk_probe = run(["python3", "-c", "import sys,json; sys.path.insert(0,sys.argv[1]); import sdk; print(json.dumps(sdk.get_hexagon_sdk_config()))", str(SCRIPTS)])
    config = json.loads(sdk_probe.stdout)
    assert config["repo"] == data["hexagon"]["sdk_repository"]
    assert config["default_version"] == data["hexagon"]["sdk_version"]
    print("Hexagon toolchain behavioral checks passed")


if __name__ == "__main__":
    main()
