"""Development probes, independent of the frozen collections and DROP."""
import json
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import unittest
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import oracle as o

SAN = "CFLAGS=-Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all"
HEADER = "Game Sea. Final. All attempts are listed. "
GOAL = "Nina Lake made a 7-yard field goal."
PARK = "Pat Nash made a 52-yard field goal."
FULL = HEADER+GOAL+" "+PARK


def build(dest,san=False,ndk=None):
    args = ["make","-s","-C",HERE,"OUT="+str(dest)]
    if san:
        args.append(SAN)
    if ndk:
        args.extend(["TARGET=android",f"ANDROID_NDK={ndk}"])
    sp.run(args,check=True)


def put(text,base=0):
    return dict(op="record",id="story",base=str(base),text=text)


def query(op="count",scope="Game Sea"):
    return dict(op="explain",id="story",text=o.prompt(op,scope))


def save(key,op="count",scope="Game Sea",base=1):
    return dict(query(op,scope),op="remember",base=str(base),key=key)


def review(key):
    return dict(op="review",id=key)


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root=Path(tmp.name)
        build(cls.root)

    def setUp(self):
        self.db=self.root/self._testMethodName
        self.cmd=[self.root/"context",self.db]

    def call(self,*requests):
        data=b"".join((json.dumps(r)+"\n").encode() for r in requests)
        it=iter(map(json.loads,sp.check_output(self.cmd,input=data).splitlines()))
        self.assertIn("entries",next(it))
        result=[]
        for _ in requests:
            x=next(it)
            if "answer" in x:
                x.update(next(it))
            result.append(x)
        self.assertIsNone(next(it,None))
        return result

    def test_unrelated_and_changed(self):
        self.call(put(FULL),save("a"),save("b",scope=""))
        self.call(put("Game Sky. Halftime. "+PARK,1))
        x,y=self.call(review("a"),review("b"))
        self.assertEqual((x["status"],x["through"],x["basis"]),("retained",2,["story",1,0,3,[1,2]]))
        self.assertEqual(y["reason"],"choose_game")
        self.call(put(FULL+" The kick is void.",2))
        x=self.call(review("a"))[0]
        self.assertEqual((x["value"],x["prior"]["value"],x["status"]),(1,2,"changed"))
        self.assertEqual(self.call(dict(op="inspect",id="story",base="1"))[0]["source"],FULL)

    def test_threshold(self):
        self.call(put("Game Sea. Halftime. "+GOAL))
        rows=self.call(*(query(k) for k in (1,2,"max","count")))
        self.assertEqual([x["value"] for x in rows],[1,None,None,None])
        self.call(put(HEADER+"No field goals were attempted.",1))
        rows=self.call(query(1),query("count"),query("max"))
        self.assertEqual([x["answer"] for x in rows],["No.","0 field goals were made.",
                                                       o.REFUSAL["no_score"]])

    def test_stable_number_unstable_citation(self):
        self.call(put(HEADER+PARK+" Next play: "+PARK+" The kick is under review."))
        rows=self.call(*(query(k) for k in ("max","first","last",1,2,3)))
        self.assertEqual([x["value"] for x in rows],[None,52,None,1,None,0])
        self.assertEqual(rows[0]["reason"],"pending")

    def test_nonadjacent_and_outcomes(self):
        text=HEADER+"Play 19: "+GOAL+" Play 20: "+PARK+" Play 19: "+GOAL+" The kick is void."
        self.call(put(text))
        x,y=self.call(query(),query("sum"))
        self.assertEqual((x["value"],y["value"],x["basis"][-1]),(1,52,[2]))

    def test_bad_evidence(self):
        self.call(put(FULL),save("c"))
        for i,text in enumerate((FULL+" "+PARK,FULL+" Same play: "+GOAL,FULL+" The kick is void. The kick counted.",
                                 FULL+"\n"+FULL,"Game Sea. Halftime. 你好","Unbound update.")):
            self.call(put(text,i+1))
            x=self.call(review("c"))[0]
            self.assertEqual((x["status"],x["value"],x["reason"]),("suspended",None,"unreadable"))
        self.call(put(FULL,7))
        self.assertEqual(self.call(review("c"))[0]["status"],"renewed")

    def test_bridge(self):
        self.call(put("Bridge Bay. The inspection passed."),save("a","inspection","Bridge Bay"),
                  save("b","clearance","Bridge Bay"))
        self.call(put("Bridge Bay. An earthquake occurred.",1))
        a,b=self.call(review("a"),review("b"))
        self.assertEqual((a["status"],b["status"],b["reason"]),("retained","suspended","reinspect"))
        self.call(put("Bridge Bay. The bridge was repainted.",2))
        self.assertEqual(self.call(review("b"))[0]["status"],"suspended")
        self.call(put("Bridge Bay. The inspection failed.",3))
        self.assertEqual(self.call(review("b"))[0]["status"],"changed")

    def test_closed_is_explicit(self):
        for i,stage in enumerate(("","Final. ","Halftime. ","Final. All attempts are listed. ")):
            self.call(put("Game Sea. "+stage+GOAL,i))
            self.assertEqual(self.call(query())[0]["value"],1 if i==3 else None)

    def test_nonpublication_and_lock(self):
        self.call(put(FULL),save("x"))
        before=self.db.read_bytes()
        req=[put(FULL),dict(put(FULL,1),op="game"),save("x"),save("story"),
             dict(put(FULL,1),junk="1"),dict(put(FULL,1),base=""),dict(query(),op="remember"),
             dict(save("unseen"),text="Is it cold?"),dict(put(FULL,1),text="x\0y")]
        self.assertTrue(all("error" in x for x in self.call(*req)))
        with sp.Popen(self.cmd,stdin=sp.PIPE,stdout=sp.PIPE) as proc:
            self.assertTrue(proc.stdout.readline())
            self.assertEqual(sp.run(self.cmd,input=b"").returncode,3)
            proc.communicate()
        self.assertEqual(before,self.db.read_bytes())

    def test_limits_and_bit_63(self):
        text=HEADER+" ".join(f"Play {i:02}: {GOAL}" for i in range(63))
        self.call(put(text),save("x"))
        answer=self.call(review("x"))[0]
        self.assertEqual(answer["basis"][-1],list(range(1,64)))
        self.call(put(text+" Play 63: "+GOAL,1))
        self.assertIsNone(self.call(review("x"))[0]["value"])
        for n in (8,9):
            text=HEADER+PARK+"".join(" Next play: "+GOAL+" The kick is under review." for _ in range(n))
            self.call(put(text,n-6))
            self.assertEqual(self.call(query("max"))[0]["value"],52 if n==8 else None)

    def test_corruption(self):
        self.call(put(FULL),save("key"))
        raw=self.db.read_bytes()
        for data in (raw[:-1],raw+b"X",raw[::-1]):
            self.db.write_bytes(data)
            self.assertEqual(sp.run(self.cmd,input=b"").returncode,4)
        # Also reject altered spans, source indices, answers and support
        # even if the accident checksum is recomputed.
        proof=8+64+3*28+len(FULL)+64
        for offset in (8+64+28+12,proof,proof+16,proof+20):
            body=bytearray(raw[:-4])
            struct.pack_into("<I",body,offset,2**32-1)
            self.db.write_bytes(body+struct.pack("<I",zlib.crc32(body)))
            self.assertEqual(sp.run(self.cmd,input=b"").returncode,4)

    def test_legacy_opt_in(self):
        self.call(dict(put(GOAL),op="game"))
        self.assertEqual(self.call(query("sum",""))[0]["value"],7)
        self.assertEqual(self.call(put(FULL,1))[0]["error"],"conflict")


if __name__=="__main__":
    unittest.main()
