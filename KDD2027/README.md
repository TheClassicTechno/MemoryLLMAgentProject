# KDD 2027 review draft

[Named PDF](main.pdf) · [Standalone source](source.zip) · [Audit and remaining checks](../review_dec25/AUDIT.md)

Run `python review_dec25/build_papers.py` from the project root to build the named paper, the preview and the ACL version and verify both archives. The named paper links to the public project. The preview omits the names and project link.

The canonical text, figures and tables remain in NAACL/submission. Run python3 KDD2027/build.py from the repository root with latexmk, acmart and the ACM bibliography style installed. This builds preview.pdf in a temporary environment and does not alter the source document. Run python3 -m unittest discover -s KDD2027 to verify the conversion. Use python3 KDD2027/build.py --authors path/to/approved.tex only with trusted, approved ACM author and affiliation commands. This generates main.pdf for author review.

The [KDD 2027 Datasets and Benchmarks call](https://kdd2027.kdd.org/datasets-and-benchmarks-track-call-for-papers/) requires author names and affiliations, a self-contained eight-page body, and reviewer access to code and data at submission. The preview is NOT a submission copy. Finalize the author roster before abstract submission. Recheck pagination after inserting the metadata. Provide a stable reviewer-accessible link, a data and code license inventory, upstream download paths, checksums, split generation, the chronology protocol and the data required to rerun each table. Do not release collaborator annotations, checkpoints or restricted data without confirming permissions. See chronology_dec21/README.md. The alternative layout is for this same single benchmark paper.

Build the named draft with `python3 KDD2027/build.py --authors KDD2027/authors.tex`. The two names and affiliations were provided on December 21. Confirm author accounts and publication permissions separately.
