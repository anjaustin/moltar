"""Fault-inject incorrect proposals outside the measured reader."""
from pathlib import Path
import subprocess as sp
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class Proof(unittest.TestCase):
    def test_proposal(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            sp.run(["make","-s","-C",HERE,"-f","Makefile","-f","checked.mk",
                    f"OUT={d}","checked"],check=True)
            sp.run(["cc","-Wall","-Wextra","-Werror","-O2","-I",HERE,"-I",d,HERE/"proof_test.c",
                    d/"store3.c",d/"shared.o",HERE/"events.c","-lz","-o",d/"proof_test"],check=True)
            self.assertIn(b"PASS",sp.check_output([d/"proof_test"]))

    def test_different_grammars_refuse_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            sp.run(["make","-s","-C",HERE,"-f","Makefile","-f","revision.mk","-f","checked.mk",
                    f"OUT={d}","all","revision","checked"],check=True)
            tools=[d/x for x in ("semantic","semantic2","semantic3")]
            wire=b'{"op":"game","id":"g","base":"0","text":"They made a 32-yard field goal."}\n'
            for tool in tools:
                db=d/(tool.name+".db")
                sp.run([tool,db],input=wire,check=True,capture_output=True)
                raw=db.read_bytes()
                for other in tools:
                    proc=sp.run([other,db],input=b"",capture_output=True)
                    self.assertEqual(proc.returncode,0 if tool==other else 4)
                    self.assertEqual(raw,db.read_bytes())


if __name__=="__main__":
    unittest.main()
