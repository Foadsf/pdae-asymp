"""Only the compiled kernel of `pdae_asymp.modelica` needs this file; everything else is in pyproject.toml.

Without a compiler the installation goes on, and the same kernel in Python is used (`_kernel_py.py`).
"""

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class Build(build_ext):
    def build_extensions(self) -> None:
        visual = self.compiler.compiler_type == "msvc"
        for e in self.extensions:
            e.extra_compile_args = ["/O2", "/fp:precise"] if visual else [
                "-O3", "-std=c99", "-ffp-contract=off", "-fstack-protector-strong",
            ]  # fmt: skip
            e.libraries = [] if visual else ["m"]
        super().build_extensions()


setup(
    ext_modules=[
        Extension(
            "pdae_asymp.modelica._kernel",
            ["pdae_asymp/modelica/_kernel.c"],
            define_macros=[("PM_PYTHON", "1")],
            py_limited_api=True,
            optional=True,
        )
    ],
    cmdclass={"build_ext": Build},
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
