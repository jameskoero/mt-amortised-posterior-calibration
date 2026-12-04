# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Convert manuscript.tex (plain article) into manuscript_gji.tex for the GJI class (gji.cls, from the
Overleaf template 'Template for Geophysical Journal International (GJIRAS)'). Compile it inside that template."""
import re, pathlib
here = pathlib.Path(__file__).resolve().parent
s = (here / "manuscript.tex").read_text()
pre, body = s.split("\\begin{document}", 1)
title = re.search(r"\\title\{\\textbf\{(.*?)\}\}", pre, re.S).group(1).strip()
abstract = re.search(r"\\begin\{abstract\}\s*\\noindent\s*(.*?)\\end\{abstract\}", body, re.S).group(1).strip()
kw = re.search(r"\\noindent\\textbf\{Keywords:\}\s*(.*?)\n", body).group(1).strip()
main = body.split("\\section{Introduction}", 1)[1]
main = "\\section{Introduction}" + main.replace("\\end{document}", "")
gji = r"""\documentclass[extra,mreferee]{gji}
\usepackage{timet}
\usepackage{graphicx,booktabs,amsmath,amssymb,natbib}
\usepackage[colorlinks=true,citecolor=blue,linkcolor=blue,urlcolor=blue]{hyperref}
\title[Calibration of deep amortised MT posteriors]{%s}
\author[J. Koero]{James Koero\\ Independent researcher, Kisumu, Kenya. E-mail: jmskoero@gmail.com; ORCID 0009-0001-8314-2682}
\date{Received 2026 December; in original form 2026 December}
\pagerange{\pageref{firstpage}--\pageref{lastpage}}
\volume{000}\pubyear{2026}
\begin{document}
\label{firstpage}
\maketitle
\begin{summary}
%s
\end{summary}
\begin{keywords}
%s
\end{keywords}
%s
\label{lastpage}
\end{document}
""" % (title, abstract, kw.replace(";", " --"), main)
(here / "manuscript_gji.tex").write_text(gji)
print("wrote manuscript_gji.tex")
