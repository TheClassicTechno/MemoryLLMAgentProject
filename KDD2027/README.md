# KDD 2027 review draft

[Named PDF](main.pdf) · [Standalone source](source.zip) · [Earlier audit](../review_dec25/AUDIT.md)

For the December 28 draft, extract [source.zip](source.zip) into an empty directory and run `latexmk -pdf main.tex` there with acmart and the ACM bibliography style installed. The PDF is a research draft. Human review of the reader disagreements and the full date experiment remain pending.

The repository-wide build scripts and shared TeX still correspond to the previous revision. Running them in place will overwrite the updated KDD files.

The [KDD 2027 Datasets and Benchmarks call](https://kdd2027.kdd.org/datasets-and-benchmarks-track-call-for-papers/) requires author names and affiliations, a self-contained eight-page body, and reviewer access to code and data at submission. The preview is NOT a submission copy. Finalize the author roster before abstract submission. Recheck pagination after inserting the metadata. Provide a stable reviewer-accessible link, a data and code license inventory, upstream download paths, checksums, split generation, the chronology protocol and the data required to rerun each table. Do not release collaborator annotations, checkpoints or restricted data without confirming permissions. See chronology_dec21/README.md. The alternative layout is for this same single benchmark paper.
