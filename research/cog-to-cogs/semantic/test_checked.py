"""Regression cases for checked delivery and changed eligibility."""
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel as p

t = p.t
TOOL = None
BLOCK = [
    "They hoped to kick a 51-yard field goal.",
    "A 51-yard field goal by Alex would be enough.",
    "They did not kick a 51-yard field goal.",
    "Alex tried a 51-yard FG.",
    "A blocked 51-yard field goal.",
    "They made a 51-yard field goal, but it was nullified.",
    "He talked about kicking a 54-yard field goal.",
    "They could have kicked a 60-yard field goal.",
    "They made no 51-yard field goal.",
    "Alex made a 50-yard field goal in practice.",
    "He made a 59-yard field goal. It never counted.",
    "They failed to kick a 52-yard field goal.",
    "There was no 45-yard field goal.",
    "Alex declined to kick a 60-yard field goal.",
    "If it had been dry, Alex made a 45-yard field goal.",
    "He claimed he kicked a 55-yard field goal.",
    "A 40-yard field goal was not made.",
    "No one made a 55-yard field goal.",
    "They scored a 51-yard f.g.",
    "He is expected to make a 58-yard field goal.",
    "He made a 52-yard field goal. It was later disallowed.",
    "She made a 52-yard field goal. The kick was later overturned.",
    "She kicked a 65-yard field goal in another game.",
    "She says he made a 56-yard field goal.",
    "He was about to kick a 54-yard field goal.",
    "The coach asked him to kick a 52-yard field goal.",
    "They kicked a 40-yard and missed a 56-yard field goal.",
    "He kicked a 59-yard   FG.",
    "A 46-yard attempt.",
]

EVENTS = [
    ("He missed a 58-yard field goal and made a 22-yard field goal.", [-58,22]),
    ("He kicked a 20-yard field goal and missed a 40-yard field goal.", [20,-40]),
    ("He kicked a 44-yard field goal, but the kick was blocked.", [-44]),
    ("He missed a tackle and kicked a 60-yard field goal.", [60]),
    ("She missed a 22-yard field goal before kicking a 33-yard field goal.", [-22,33]),
    ("A 52-yard field goal fell short. He kicked a 24-yard field goal.", [-52,24]),
    ("They scored a 41-yard field goal. The 51-yard FG was blocked.", [41,-51]),
    ("He kicked a 17, 31, and a 35-yard field goal. He converted a 43 yarder.", [17,31,35,43]),
    ("He kicked a 48- and a 48-yard field goal. Then he kicked a 49-yard FG, winning.", [48,48,49]),
    ("He kicked a 41-yard field goal. His 57-yard attempt sailed wide left.", [41,-57]),
    ("He kicked a 60-yard field goal. They called timeout before the kick could begin. "
     "The second try was no good. They scored a 27-yard field goal.", [-60,27]),
]


def explain(q, name):
    return dict(t.ask(q, name), op="explain")


class Checked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.tool = TOOL or Path(cls.work.name)/"semantic3"
        if not TOOL:
            sp.run(["make", "-C", HERE, "-f", "Makefile", "-f", "checked.mk",
                    f"OUT={cls.work.name}", "checked"], check=True, stdout=sp.DEVNULL)

    def call(self, *req):
        db = Path(self.work.name)/self._testMethodName
        return list(map(json.loads, sp.check_output([self.tool, db], input=t.wire(*req)).splitlines()))[1:]

    def test_qualifications(self):
        self.call(*(t.put(t.TEXT+" "+s, str(i), op="game") for i,s in enumerate(BLOCK)))
        rows = self.call(*(t.ask(t.LONG, str(i)) for i in range(len(BLOCK))))
        for text,row in zip(BLOCK, rows[1::2]):
            self.assertEqual((row["decision"],row["sources"]), ("defer",[]), text)

    def test_eligible_positions(self):
        self.call(*(t.put(s,str(i),op="game") for i,(s,_) in enumerate(EVENTS)))
        for i,(text,values) in enumerate(EVENTS):
            doc,*out = self.call(t.inspect(str(i)), *(t.ask(q,str(i)) for q in p.QUESTIONS))
            self.assertFalse(doc["incomplete"],text)
            self.assertEqual([f[1] if f[0]=="made" else -f[1] for f in doc["facts"]],values)
            self.assertEqual([x["answer"] for x in out[::2]],
                             [p.DEFER if n<0 else str(n) for n in p.answers(values)])
            self.assertEqual(out[9]["sources"],[[str(i),1,[j for j,n in enumerate(values) if n>0]]])

    def test_remove_winner(self):
        text = "Éva made a 56-yard field goal. He made a 44-yard field goal."
        for i,verb in enumerate(("made","missed","planned","made")):
            self.call(t.put(text.replace("made",verb,1),base=i,op="game"))
            a,m = self.call(explain(t.LONG,"a"))
            self.assertEqual(a["answer"],["The longest field goal was 56 yards.",
                                         "The longest field goal was 44 yards.",
                                         p.DEFER, "The longest field goal was 56 yards."][i])
            self.assertEqual(m["sources"],[] if i==2 else [["a",i+1,[int(i==1)]]])

    def test_fee_phrasing(self):
        self.call(t.put(t.LOOM))
        self.assertEqual(self.call(explain(t.Q,"*"))[0]["answer"],p.UNKNOWN)
        self.call(t.put("The monthly fee at Loom is $0.","b"))
        qs = list(p.fees())[0][2][:3]
        out = self.call(*(explain(q["text"],"*") for q in qs))
        self.assertEqual([x["answer"] for x in out[::2]],[
            "The current monthly fee at Loom is $0.", "The old monthly fee at Loom was $19.",
            "The proposed but unapproved monthly fee at Loom was $26."])


if __name__=="__main__":
    if len(sys.argv)>1 and not sys.argv[1].startswith("-"):
        TOOL = Path(sys.argv.pop(1)).resolve()
    unittest.main()
