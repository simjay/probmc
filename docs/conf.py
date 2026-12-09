from importlib.metadata import version as package_version

project = "ProbMC"
author = "Jaehyun Sim"
release = package_version("probmc")
extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest", "sphinx.ext.napoleon"]
html_theme = "basic"
html_title = f"ProbMC {release}"
templates_path = ["_templates"]
html_static_path = ["_static"]
html_favicon = "_static/probmc-mark.svg"
html_css_files = ["notebook.css"]
html_js_files = [("notebook.js", {"defer": "defer"})]
html_baseurl = "https://simjay.github.io/probmc/"
