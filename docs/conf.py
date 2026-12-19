"""Sphinx configuration for the pyCD documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "pyCD"
author = "Youheng Bai, Xueyi Li, Tengteng Cheng, Mingliang Hou, Teng Guo, Jiaqi Zheng, Zitao Liu"
copyright = "2026, the pyCD authors"
release = "0.1.0"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

# Heavy or optional runtime dependencies are mocked so the docs build
# without a GPU stack.
autodoc_mock_imports = [
    "torch",
    "dgl",
    "torch_geometric",
    "networkx",
    "wandb",
    "sklearn",
    "scipy",
    "joblib",
    "pandas",
    "numpy",
    "tqdm",
    "yaml",
]
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = "furo"
html_title = "pyCD"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/pycd-team/pycd-toolkit",
    "source_branch": "main",
    "source_directory": "docs/",
}
