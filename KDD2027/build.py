"""Build the ACM layout of the same paper. No changes to the ACL source tree."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "NAACL" / "submission"


def render(tex, authors=None):
    named = bool(authors)
    if not authors:
        authors = r"\author{Review draft}\affiliation{\institution{Author details pending}\country{}}"
    elif not all(m in authors for m in (r"\author{", r"\affiliation{", r"\institution{")):
        raise ValueError("Author file must supply the approved ACM metadata")
    start = tex.index(r"\usepackage{tikz}")
    title = tex.index(r"\title{")
    body = tex.index(r"\begin{document}")
    if tex.count(r"\maketitle") != 1 or tex.count(r"\end{abstract}") != 1:
        raise ValueError("Unexpected source layout")
    preamble = r"""\documentclass[sigconf,review,balance=false]{acmart}
\acmConference[KDD 2027]{KDD 2027 Datasets and Benchmarks Track}{2027}{Review draft}
\setcopyright{none}
\acmDOI{}
\acmISBN{}
\settopmatter{printacmref=true}
\acmYear{2027}
\citestyle{acmauthoryear}
\emergencystretch=1.5em
"""
    if named:
        preamble += r"\def\studyrepo{https://github.com/TheClassicTechno/MemoryLLMAgentProject}" + "\n"
    prefix = tex[start:title]
    name = tex[title:tex.index(r"\author{")].replace(r"\\ ", " ")
    text = tex[body:].replace(r'\maketitle','').replace(
        r'\end{abstract}',r'\end{abstract}'+'\n'+r'\maketitle')
    text = text.replace(r'\bibliography{custom}',r'\bibliographystyle{ACM-Reference-Format}'+'\n'+r'\bibliography{custom}')
    text = text.replace(r"}+\textsc{", r"}+\allowbreak\textsc{")
    metadata = r"""\ccsdesc[500]{Information systems~Retrieval effectiveness}
\ccsdesc[300]{Computing methodologies~Natural language processing}
\keywords{agent memory, evidence retrieval, evaluation, conversational question answering}
"""
    text = text.replace(r'\maketitle', metadata + r'\maketitle')
    descriptions = [
        'The stream feeds a bounded store before the query arrives. The selector then passes a subset to the reader. A separate path allows full history search.',
        'Three panels show recall by memory budget and delay, then separate a 15.5 point selector gain from 53.2 additional points due to access. Old targets disappear from a recency buffer.',
        'For LoCoMo and LongMemEval, the plots compare selection gains at fixed access with gains from full access as the store grows. At 50 turns, full access contributes more along the bounded-first path.'
    ]
    for start, desc in zip(['The agent decides', 'Required-fact recall under', 'Gain from dense over'], descriptions):
        anchor = r'\caption{' + start
        if text.count(anchor) != 1:
            raise ValueError('Check the figure description for ' + start)
        text = text.replace(anchor, r'\Description{' + desc + '}\n' + anchor)
    text = text.replace(r'\caption{Storage and display limits',
                        r'\Description{Complete recall rises with storage for both selectors. The gap between five and ten displayed turns grows as more evidence survives.}' + '\n' +
                        r'\caption{Storage and display limits')
    return preamble+prefix+name+authors+'\n'+text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--authors",type=Path, help="Trusted, approved ACM author and affiliation LaTeX")
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        for f in SOURCE.glob('*'):
            if f.name=="tables":
                shutil.copytree(f,d/"tables")
            elif f.suffix in ('.bib','.tex','.pdf') and f.stem!='main':
                shutil.copy(f,d/f.name)
        (d/'main.tex').write_text(render((SOURCE/'main.tex').read_text(),args.authors.read_text() if args.authors else None))
        proc=subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","main.tex"],
                            cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
        log=(d/'main.log').read_text(errors="replace")
        if proc.returncode or "undefined citations" in log or "undefined references" in log:
            raise RuntimeError(proc.stdout[-1600:])
        print('\n'.join(l for l in log.splitlines() if 'Overfull' in l or 'Output written' in l))
        shutil.copyfile(d/'main.pdf',HERE/('main.pdf' if args.authors else 'preview.pdf'))
