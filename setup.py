import os

from setuptools import find_packages, setup

version_py = os.path.join(os.path.dirname(__file__), "pangaea", "version.py")
version = open(version_py).read().strip().split("=")[-1].replace('"', "").strip()
read_me = open("README.md", encoding="utf8").read()
setup(
    name="pangaea",
    version=version,
    description="Adversarial robustness evaluation of geospatial foundation models (built on the PANGAEA benchmark)",
    author="Pangaea Bench Team",
    author_email="",
    url="https://github.com/yurujaja/geofm-bench",
    license="GPL-3.0-only",
    long_description=read_me,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests", "tests.*"]),
)
