import os
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _strip_openmp_from_build_config():
    for key in ("CFLAGS", "CPPFLAGS", "CXXFLAGS", "LDFLAGS"):
        if key in os.environ:
            os.environ[key] = os.environ[key].replace("-fopenmp", "")
    for key in ("CFLAGS", "PY_CFLAGS", "CONFIGURE_CFLAGS", "LDSHARED"):
        value = sysconfig.get_config_var(key)
        if isinstance(value, str) and "-fopenmp" in value:
            sysconfig.get_config_vars()[key] = value.replace("-fopenmp", "")


_strip_openmp_from_build_config()


class OptionalBuildExt(build_ext):
    """Build optional extensions without blocking pure-Python installation."""

    @staticmethod
    def _remove_unsupported_flags(command):
        return [flag for flag in command if flag != "-fopenmp"]

    def _sanitize_compiler_flags(self):
        for attr in ("compiler_so", "compiler_cxx", "linker_so"):
            command = getattr(self.compiler, attr, None)
            if command:
                setattr(self.compiler, attr, self._remove_unsupported_flags(command))

    def run(self):
        try:
            self._sanitize_compiler_flags()
            super().run()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f"warning: optional Xponge C++ extensions were not built: {exc}")

    def build_extension(self, ext):
        try:
            self._sanitize_compiler_flags()
            super().build_extension(ext)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f"warning: optional extension {ext.name} was not built: {exc}")


def _optional_extensions():
    try:
        import pybind11
    except ImportError:
        return []

    return [
        Extension(
            "Xponge._compiled_topology_cpp",
            ["Xponge/_compiled_topology_cpp.cpp"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-std=c++17"],
        )
    ]


EXT_MODULES = _optional_extensions()

if __name__ == "__main__":
    # Metadata is defined in pyproject.toml (PEP 621).
    setup(
        ext_modules=EXT_MODULES,
        cmdclass={"build_ext": OptionalBuildExt} if EXT_MODULES else {},
    )
