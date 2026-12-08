import importlib.metadata

project = "ProbMC"
author = "Jaehyun Sim"
release = importlib.metadata.version("probmc")
extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest", "sphinx.ext.napoleon"]
html_theme = "sphinx_rtd_theme"
html_title = f"ProbMC {release}"
