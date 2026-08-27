# Final report (CVPR template)

Official course template (`cvpr.sty`). Body must be **5--7 pages**.

## Authors (proposal order)

- Kelvin Nii Odoi Sowah (22424150) -- knosowah@st.ug.edu.gh
- Essilfie Benjamin Alex (22424162) -- abessilfie@st.ug.edu.gh
- Shadrack Bentil (22424652) -- sbentil005@st.ug.edu.gh

All: MSc Computer Science, Cohort A.

## Compile

From this folder, with [Tectonic](https://tectonic-typesetting.github.io/) or pdfLaTeX+bibtex:

```bash
# after training
python ../scripts/write_macros.py
python ../scripts/make_figures.py
tectonic -X compile final_report.tex
python3 -c "from pypdf import PdfReader; print(len(PdfReader('final_report.pdf').pages), 'pages')"
```

Overleaf: upload this directory, compiler **pdfLaTeX**, bibliography **bibtex**. Download PDF and check page count.

Do not edit `results_macros.tex` by hand; it is generated from `outputs/metrics/`.
