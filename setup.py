from pathlib import Path

from setuptools import find_packages, setup

here = Path(__file__).parent

setup(
    name="pycd",
    version="0.1.0",
    description="A benchmark and library of cognitive diagnosis models for intelligent education",
    long_description=(here / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Youheng Bai, Xueyi Li, Tengteng Cheng, Mingliang Hou, Teng Guo, Jiaqi Zheng, Zitao Liu",
    url="https://github.com/pycd-team/pycd-toolkit",
    project_urls={
        "Documentation": "https://pycd.io",
        "Source": "https://github.com/pycd-team/pycd-toolkit",
    },
    license="MIT",
    packages=find_packages(include=("pycd", "pycd.*")),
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
    extras_require={
        # ICDM, RCD and DisenGCD graph construction
        "graph": ["dgl", "networkx"],
        # RMCD
        "pyg": ["torch_geometric"],
        # Hyper-parameter sweeps and experiment tracking (examples/)
        "wandb": ["wandb"],
        # Analysis scripts under examples/analysis
        "analysis": ["matplotlib"],
        "test": ["pytest"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
