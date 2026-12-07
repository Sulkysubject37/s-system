const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // 1. Shared dynamic library (C-ABI) for Python / external interop
    const c_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const lib = b.addLibrary(.{
        .name = "ssystem",
        .root_module = c_abi_mod,
        .linkage = .dynamic,
    });
    b.installArtifact(lib);

    // 2. Standalone CLI benchmark & test runner executable
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const exe = b.addExecutable(.{
        .name = "s-system-cli",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    // 3. Automated Unit tests
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/test_s_system.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const unit_tests = b.addTest(.{
        .name = "unit-tests",
        .root_module = test_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const test_step = b.step("test", "Run library unit tests");
    test_step.dependOn(&run_unit_tests.step);

    // 4. Run CLI executable step
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    const run_step = b.step("run", "Run the S-System CLI benchmark");
    run_step.dependOn(&run_cmd.step);
}
