import unittest
from build import SOURCE, render


class Layout(unittest.TestCase):
    def setUp(self):
        self.original = (SOURCE/"main.tex").read_text()

    def test_unchanged_content(self):
        preview = render(self.original)
        self.assertNotIn("Anonymous ACL submission", preview)
        self.assertEqual(preview.count(r"\Description{"), 3)
        self.assertIn(r"\keywords{", preview)
        self.assertIn(r"\ccsdesc", preview)
        self.assertIn("Author details pending", preview)
        self.assertEqual(self.original.split(r"\end{abstract}")[0].split(r"\begin{abstract}")[1],
                         preview.split(r"\end{abstract}")[0].split(r"\begin{abstract}")[1])
        self.assertEqual(self.original.split(r"\appendix")[1],preview.split(r"\appendix")[1])
        self.assertEqual(preview.count(r"\maketitle"),1)
        self.assertLess(preview.index(r"\end{abstract}"),preview.index(r"\maketitle"))

    def test_metadata(self):
        with self.assertRaises(ValueError):
            render(self.original, "author only")
        author = r"\author{Test}\affiliation{\institution{Test}\country{Test}}"
        paper = render(self.original,author)
        self.assertIn(author,paper)
        self.assertNotIn("Author details pending",paper)
