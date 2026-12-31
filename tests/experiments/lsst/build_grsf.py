"""Build the archived shapeletForest dependency in a new external directory.

Usage: python build_grsf.py CHECKOUT OUTPUT

CHECKOUT must contain the original shapeletForest package at the revision
in historical.py. No downloads or environment-wide installation occur.
"""
import hashlib
import os
from pathlib import Path
import sys

SOURCE_SHA256 = "1fe2ce389b8e4be8c9f61199250f1def617aebc3acfd67ed8d45ab5296f1a2f9"


def build(checkout, directory):
    from Cython.Build import cythonize
    import numpy as np
    from setuptools import Extension, setup

    original = checkout / "shapeletForest"
    source = {p.name: p.read_bytes() for p in sorted(original.iterdir())
              if not p.name.startswith(".") and p.suffix in (".pyx", ".pxd", ".py")}
    digest = hashlib.sha256(b"".join(k.encode() + b"\0" + v for k, v in source.items())).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Unexpected shapeletForest source {digest}")
    directory.mkdir(parents=True, exist_ok=False)
    os.chdir(directory)
    package = Path("shapeletForest")
    package.mkdir()
    for name, contents in source.items():
        code = contents.decode()
        if name == "ensemble.py":
            code = code.replace("from sktime.classifiers.base import BaseClassifier", "")
            code = code.replace("base_estimator=", "estimator=")
        if name in ("ensemble.py", "tree.py"):
            code = code.replace("BaseEstimator, ClassifierMixin", "ClassifierMixin, BaseEstimator")
        if name == "_tree_builder.pyx":
            # Cython 3 permits cpdef on functions, but the variable local
            # to remake_branch_node must be cdef, just like its siblings.
            code = code.replace("cpdef Node node = Node(NodeType.branch)",
                                "cdef Node node = Node(NodeType.branch)")
        if name == "distance.pyx":
            code = code.replace("dtype=np.int)", "dtype=int)")
        (package / name).write_text(code)
    # Avoid the original x86-only compiler options. Keep the Cython 0.29
    # exception convention used in the source.
    modules = [package / name for name in source if name.endswith(".pyx")]
    extensions = [Extension(f"shapeletForest.{p.stem}", [str(p)], include_dirs=[np.get_include()])
                  for p in modules]
    setup(name="shapeletForest", packages=["shapeletForest"],
          ext_modules=cythonize(extensions, compiler_directives={
              "language_level": 3, "legacy_implicit_noexcept": True}),
          script_args=["build_ext", "--inplace"])
    (package / "lsst_source.sha256").write_text(digest)


if __name__ == "__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
