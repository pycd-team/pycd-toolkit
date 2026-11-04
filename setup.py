from setuptools import setup, find_packages

setup(
    name="pycd",
    version="0.1.0",
    description="A Python library for Cognitive Diagnosis models in intelligent education",
    author="lycyhrc",
    url="https://github.com/lycyhrc/PYCD",
    license="MIT",
    packages=find_packages(exclude=("reproduction", "reproduction.*")),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.7.0",
        "numpy",
        "pandas",
        "tqdm",
        "scikit-learn",
        "PyYAML",
        "joblib",
        "scipy",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
