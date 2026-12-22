from persona import disjoint,hits
import unittest
class Persona(unittest.TestCase):
    def test_messages_or_questions(self):
        first=('Ask',['a','b'],1)
        self.assertEqual(list(disjoint([first,('other',['A!'],0),('ASK.',['c'],0),('new',['?'],0)])),[first])
    def test_eviction(self):
        self.assertEqual(list(hits('marked',['marked']+['filler']*99,0)),[1,0])
