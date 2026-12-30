from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="first-contact-physics",
    version="0.1.0",
    packages=["first_contact"],
    ext_modules=[Pybind11Extension("first_contact._core", ["src/bindings.cpp"], cxx_std=17,
                                   depends=["src/engine.hpp", "src/runtime.hpp", "src/env.hpp"],
                                   extra_compile_args=["-O3"])],
    cmdclass={"build_ext": build_ext},
    license="Apache-2.0",
    install_requires=["numpy"],
    extras_require={"dev": ["mujoco", "pytest", "scipy", "pillow"], "rl": ["torch", "gymnasium"]},
)
