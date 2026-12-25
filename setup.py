"""Setup metadata for DRISHTI AI — Intelligent Computer Vision Studio.

Authoritative installation uses an isolated Python 3.11.9 virtual environment
with explicit CUDA PyTorch wheels and ``ultralytics --no-deps`` as documented
in ``ENVIRONMENT.md`` so ``opencv-contrib-python`` and ``opencv-python`` do
not conflict.
"""

from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="drishti-ai",
    version="2.0.0",
    author="N K Vagish",
    description=(
        "DRISHTI AI (दृष्टि) — Intelligent Computer Vision Studio built with Streamlit, "
        "PyTorch CUDA, YOLOv8, MediaPipe, and OpenCV."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/nkvagish-netizen/drishti-ai",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.11,<3.12",
    # Keep install_requires empty because CUDA-enabled PyTorch (+cu132) requires
    # PyTorch's extra wheel index and Ultralytics must be installed with
    # --no-deps after opencv-contrib-python. Follow ENVIRONMENT.md for setup.
    install_requires=[],
)
