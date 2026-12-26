"""Build both layouts and check standalone source packages against the PDFs."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'KDD2027'))
from build import render, SOURCE

# acl-org/acl-style-files at d5adc823ff0f80f98c80405ca0ab66c68e684409
STYLES = {
    'acl.sty': '19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de',
    'acl_natbib.bst': '6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e',
}


def compile_tex(folder):
    run = subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'],
                         cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(run.stdout[-1600:])
    log = (folder / 'main.log').read_text(errors='replace')
    for warning in ['undefined citations', 'undefined references', 'multiply defined', 'Overfull']:
        if warning in log:
            raise RuntimeError(warning)


def pdf_text(path):
    return subprocess.check_output(['pdftotext', '-layout', path, '-'])


def package(acl):
    dest = ROOT / ('ACL2027' if acl else 'KDD2027')
    dest.mkdir(exist_ok=True)
    files = sorted([*SOURCE.glob('*.tex'), *SOURCE.glob('tables/*.tex'),
                    *SOURCE.glob('fig_*.pdf'), SOURCE / 'custom.bib'])
    if acl:
        files += [SOURCE / name for name in STYLES]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        archive = stage / 'source.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for path in files:
                data = path.read_bytes()
                if path.suffix in ('.tex', '.bib'):
                    text = data.decode()
                    if not acl and path.name == 'main.tex':
                        text = render(text, (dest / 'authors.tex').read_text())
                    data = ''.join(line for line in text.splitlines(True)
                                   if not line.lstrip().startswith('%')).encode()
                z.writestr(zipfile.ZipInfo(path.relative_to(SOURCE).as_posix()), data,
                           compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)
        compile_tex(stage)
        original = (SOURCE if acl else dest) / 'main.pdf'
        text = pdf_text(original)
        if text != pdf_text(stage / 'main.pdf') or b'??' in text:
            raise RuntimeError('Check rendered text for ' + str(dest))
        if acl:
            shutil.copyfile(original, dest / 'main.pdf')
        shutil.copyfile(archive, dest / 'source.zip')
        print(dest.name, text.count(b'\x0c'), 'pages, standalone source verified')


if __name__ == '__main__':
    for name, digest in STYLES.items():
        if sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Unexpected ACL file ' + name)
    compile_tex(SOURCE)
    for args in (['--authors', ROOT / 'KDD2027/authors.tex'], []):
        subprocess.run([sys.executable, ROOT / 'KDD2027/build.py', *args], check=True)
    for acl in (True, False):
        package(acl)
