Snapdragon builds currently make toolchain choices in several places. As a result, CMake, Android, Linux, and Windows builds can use incompatible SDK, compiler, NDK, or container versions. Build modes that use only OpenCL or a Hexagon stub can also fail because they require tools that are not needed for that mode.

Improve the Snapdragon build support so all relevant build entry points agree on the selected toolchain and reject incompatible installations with clear errors. The selected Android and Linux environments must be reproducible, and native configuration must verify the installed components before using them. Keep command-line overrides working where they are supported.

OpenCL-only builds should not require Hexagon components, and stub builds should remain usable without a Hexagon SDK. Existing dual-backend builds, supported platform targets, and documented aliases must continue to work.
