"""Offline tests for the Linux target and dependency audit."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_linux as linux


def binary(arch="aarch64", flavor="dual"):
    machine, loader = linux.MACHINES[arch]
    data = bytearray(64)
    data[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", data, 16, 3, machine)
    if flavor in ("cuda", "dual"):
        data += b"cuInit\0cublasLtMatmul\0.target sm_75\n.target sm_80\n.target sm_89\n"
    if flavor in ("vulkan", "dual"):
        data += b"libvulkan.so.1"
    info = f"[Requesting program interpreter: {loader}]\n (NEEDED) Shared library: [libc.so.6]\n"
    return bytes(data), info


class LinuxAuditTests(unittest.TestCase):
    def test_six_flavors(self):
        for arch in linux.MACHINES:
            for flavor in linux.FLAVORS:
                result = linux.check_elf(*binary(arch, flavor), arch, flavor)
                self.assertFalse(result["device_tested"])
                self.assertEqual(result["ptx_markers"]["75"], int(flavor != "vulkan"))

    def test_invalid_headers(self):
        data, info = binary()
        for bad in [data[:16], b"MZ" + data[2:], data[:5] + b"\x02" + data[6:],
                    binary("x86_64")[0], data[:16] + b"\x02" + data[17:]]:
            with self.assertRaises(ValueError):
                linux.check_elf(bad, info, "aarch64", "dual")

    def test_invalid_dependencies(self):
        data, info = binary()
        for bad in [info.replace("aarch64", "x86-64"), info + " (RPATH) [.]",
                    info + " (RUNPATH) [/tmp]", info + "(NEEDED) Shared library: [libcuda.so.1]",
                    info.replace("libc.so.6", "libpython.so"), info + info]:
            with self.assertRaises(ValueError):
                linux.check_elf(data, bad, "aarch64", "dual")

    def test_missing_loader_or_kernel(self):
        data, info = binary()
        for marker in (b"cuInit", b"cublasLtMatmul", b"libvulkan.so", b"sm_75", b"sm_80", b"sm_89"):
            with self.assertRaises(ValueError):
                linux.check_elf(data.replace(marker, b""), info, "aarch64", "dual")

    def test_wrong_flavor(self):
        for flavor in ("cuda", "vulkan"):
            with self.assertRaises(ValueError):
                linux.check_elf(*binary(), "aarch64", flavor)


if __name__ == "__main__":
    unittest.main()
