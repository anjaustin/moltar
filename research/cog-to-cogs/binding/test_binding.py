"""Standalone, reference-free token and position checks on the new clock pairs."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import clock_trace as b
import math_replay as arithmetic
import minutes
import name_scores
import numerics
import order
import replay


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = b.ledger("fresh.jsonl")

    def test_answers(self):
        with redirect_stdout(io.StringIO()):
            xs = b.summarize(self.rows)
        self.assertEqual(sum(x["ok"] for x in xs),84)
        self.assertEqual(Counter((x["route"],x["slot"]) for x in xs if not x["ok"]),{(1,0):16})
        self.assertEqual(sum(x["ok"] and y["ok"] for x,y in zip(xs[::2],xs[1::2])),34)
        self.assertEqual([i for i,x in enumerate(xs) if x["out"][1]!=xs[i^1]["out"][-1]],[28,43,98])

    def test_crossed_times(self):
        for original,other in (("16:03","16:57"),("16:57","16:03")):
            self.assertEqual(minutes.classify(original,other,original,other),(False,True))
            self.assertEqual(minutes.classify(original,other,other,original),(True,False))
            self.assertEqual(minutes.classify(original,other,original,original),(False,False))
            self.assertEqual(minutes.classify(original,other,other,other),(True,True))
            for outside in (None,"16:30"):
                self.assertEqual(minutes.classify(original,other,other,outside),"other")
        with self.assertRaises(AssertionError):
            minutes.classify("16:03","16:03","16:03","16:03")

    def test_mutations(self):
        for i,k,v in ((0,1,"missing"),(0,2,1),(0,3,"Bus A leaves at 09:12."),
                      (1,1,0),(1,2,[7,7]),(1,3,""),(4,0,1),(5,1,3),
                      (6,2,[7]),(7,3,"00"),(9,3,"00"),(11,2,[])):
            rows = deepcopy(self.rows)
            rows[i][k] = v
            with self.subTest(row=i,index=k),self.assertRaises(AssertionError):
                b.summarize(rows)

    def test_complete_transfer(self):
        rows = deepcopy(self.rows)
        # Valid tokens and valid surface text, but the unmodified answer in
        # place of the opposite answer. String integrity alone would pass.
        rows[6][2:] = rows[1][2:]
        with self.assertRaises(AssertionError):
            b.summarize(rows)

    def test_route_order(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(order.check(order.ledger()),([(98,48),(64,14),(52,2),(98,48)],[297]))

    def test_order_mutations(self):
        original = order.ledger()
        for i,k,v in ((0,0,"missing"),(0,1,1),(1,2,original[5][2]),(2,3,original[3][3]),
                      (3,4,[7,7]),(297,5,""),(400,4,original[401][4])):
            rows = original.copy()
            rows[i] = original[i].copy()
            rows[i][k] = v
            with self.subTest(row=i,index=k),self.assertRaises(AssertionError):
                order.check(rows)

    @unittest.skipUnless((b.RAW/"binding-echo/records.lock").exists(),"local records required")
    def test_replay(self):
        with redirect_stdout(io.StringIO()):
            b.raw()
            order.raw()


@unittest.skipUnless((b.RAW/"binding-redirect/records.lock").exists(),"local interventions required")
class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = replay.check_locks()
        cls.endpoints = replay.controls(cls.rows)
        cls.vocab = {**b.vocab("pieces.tsv"),**b.vocab("focus.tsv"),**b.vocab("echo.tsv"),
                     **b.vocab("interventions.tsv")}

    def test_streams(self):
        with redirect_stdout(io.StringIO()):
            replay.run()

    def test_exact_state(self):
        rows = replay.read("state")
        with redirect_stdout(io.StringIO()):
            summaries = replay.state(self.endpoints,rows)
        self.assertEqual(summaries[4032],((92,89,2,110),0,0))
        self.assertEqual(summaries[(1<<22)-1],((92,92,0,128),128,128))
        self.assertEqual(summaries[(1<<21)-1],((92,92,0,128),128,0))
        k = next(j for j,v in enumerate(rows) if v[2]==(1<<22)-1)
        for i,new in ((1,1),(2,0),(3,rows[0][3]),(4,[0,1]),(5,0),(6,0)):
            bad = rows.copy()
            bad[k] = rows[k].copy()
            bad[k][i] = new
            with self.subTest(field=i),self.assertRaises(AssertionError):
                replay.state(self.endpoints,bad)

    def test_letter_read(self):
        rows = replay.read("mentions")
        with redirect_stdout(io.StringIO()):
            counts = replay.mentions(self.rows,rows)
        self.assertEqual(counts["natural",True,False],12)
        self.assertEqual(counts["natural",True,True],8)
        for k,v in ((79,1e3),(0,1e4),(71,float("nan"))):
            bad = rows.copy()
            bad[0] = deepcopy(rows[0])
            bad[0][-1][k] = v
            with self.subTest(position=k),self.assertRaises(AssertionError):
                replay.mentions(self.rows,bad)

    def test_writes(self):
        data = replay.read("writes")
        keys = (replay.folder("writes")/"writes.bin").read_bytes()
        with redirect_stdout(io.StringIO()):
            origin = replay.early(self.rows)
            effect = replay.writes(self.rows,origin,data,keys)
        self.assertEqual(effect[4095],(36,16,0,64,0,0))
        self.assertEqual(effect[1044480],(4,0,0,55,0,0))
        self.assertEqual(effect[1048575],(40,20,0,64,64,64))
        self.assertEqual(effect[524287],effect[1048575])
        self.assertEqual(effect[1046495],(40,20,0,64,64,0))
        j = next(k for k,x in enumerate(data) if x[:2]==[2,1048575])
        for field,value in ((0,3),(1,0),(2,[7]),(3,[1,0]),(4,0)):
            bad = data.copy()
            bad[j] = data[j].copy()
            bad[j][field] = value
            with self.subTest(field=field),self.assertRaises(AssertionError):
                replay.writes(self.rows,origin,bad,keys)
        for k in (j,102,104):
            changed = bytearray(keys)
            changed[256*k] ^= 1
            with self.subTest(key=k),self.assertRaises(AssertionError):
                replay.writes(self.rows,origin,data,changed)

    def test_minute_layout(self):
        raw = (minutes.ROOT/"formation-san.bin").read_bytes()
        self.assertEqual(len(raw),2*minutes.PAIR)
        for offset in (0,minutes.PAIR):
            pair = bytearray(raw[offset:offset+minutes.PAIR])
            obs,diff = minutes.vectors(pair)
            self.assertEqual(len(obs),58)
            self.assertEqual(diff,((71,72,73,74,75,79,80,81,82,83),)*2)
            for i in (0,2*minutes.ROW,2*minutes.ROW+16383,2*minutes.ROW+16384,
                      2*(minutes.ROW+minutes.ENTRY)+7*minutes.ROW+4096,minutes.PAIR-1):
                pair[i] ^= 1
                with self.subTest(offset=offset,index=i),self.assertRaises(AssertionError):
                    minutes.vectors(pair)
                pair[i] ^= 1

    def test_minute_effects(self):
        rows = minutes.examples()
        data = replay.read("formation")
        raw = (minutes.ROOT/"formation.bin").read_bytes()
        table = name_scores.pieces(minutes.ROOT/"pieces.txt")
        with redirect_stdout(io.StringIO()):
            c,_ = minutes.observations(rows,data,raw,table)
            checks = minutes.positions(rows,raw,c)
            destinations = minutes.destinations(rows,c)
            a,x = minutes.results(rows,c,range(32))
            b,y = minutes.results(rows,c,range(32,92))
        for pos,expected in ((53,[46,92,1472,92,15]),(71,[46,92,1472,92,31]),(95,[16,0,0,0,10])):
            self.assertEqual([checks[pos,k] for k in ("pairs","early","heads","late","answer")],expected)
        self.assertEqual(destinations,{7:1,19:4,27:5})
        self.assertEqual(a[7],(1,0,0,1,0,0,0,1,32,17,32,32,0,0))
        self.assertEqual(b[7],(0,0,1,0,0,0,0,0,51,25,60,60,0,0))
        self.assertEqual(a[19],(12,3,0,12,3,0,0,12,32,32,0,0,32,0))
        self.assertEqual(b[19],(26,9,0,30,10,0,0,31,51,51,0,0,60,0))
        self.assertEqual(a[27],(13,4,0,13,4,0,0,13,32,32,0,0,32,0))
        self.assertEqual(b[27],(31,13,1,34,14,0,0,34,51,51,0,0,60,0))
        self.assertEqual(Counter(x[27])+Counter(y[27]),
                         {(True,False):36,(False,True):4,(True,True):11,(False,False):11})
        self.assertEqual([c[44,m][2] for m in (-1,13,15,17,19,27)],
                         ["14:06","14:14","14:14","14:14","14:14","14:29"])
        self.assertEqual(c[45,-1][2],"14:29")
        for row,field,value in ((0,3,[1,0]),(1,0,0),(2,4,0),(3,1,0),(4,2,[2,7]),
                                (6,3,[float("nan"),0]),(9,4,2),(15,2,[7])):
            bad = data.copy()
            bad[row] = data[row].copy()
            bad[row][field] = value
            with self.subTest(row=row,field=field),self.assertRaises(AssertionError):
                minutes.observations(rows,bad,raw,table)

    def test_boundary(self):
        data = replay.read("boundary")
        raw = (replay.folder("boundary")/"boundary.bin").read_bytes()
        with redirect_stdout(io.StringIO()):
            (a,x),(c,y) = replay.boundary(self.rows,data,raw)
        self.assertEqual(a[7],(24,12,0,64,64,64))
        self.assertEqual(c[7],(38,19,0,94,94,100))
        self.assertEqual(a[16],(9,0,3,61,50,0))
        self.assertEqual(c[16],(18,3,8,94,81,0))
        self.assertEqual([u[2] for u in x+y],[64,64,64,100,95,100])
        j = next(i for i,row in enumerate(data) if row[:2]==[88,7])
        for field,v in ((0,89),(1,6),(2,[7]),(2,[7,7]),(2,data[j-1][2]),(3,[1,0]),(4,0),(4,1)):
            bad = data.copy()
            bad[j] = data[j].copy()
            bad[j][field] = v
            with self.subTest(field=field,value=v),self.assertRaises(AssertionError):
                replay.boundary(self.rows,bad,raw)
        for n in (0,14336*73+12345,len(raw)-1):
            bad = bytearray(raw)
            bad[n] ^= 1
            with self.subTest(offset=n),self.assertRaises(AssertionError):
                replay.boundary(self.rows,data,bad)

    def test_arithmetic(self):
        traces = [numerics.residual((numerics.RIBBON/k).read_bytes()) for k in ("cross.raw","phone.raw")]
        samples = [numerics.observed((numerics.ROTATE/k).read_bytes()) for k in ("cross.raw","phone.raw")]
        answers = [r[1][0][1] for r in traces]
        theta,c,s = samples[0][0][(71*32+14)*3:][:3]
        other = samples[1][0][(71*32+14)*3+2]
        self.assertEqual(numerics.sine(theta,s,other),s)
        with redirect_stdout(io.StringIO()):
            numerics.exchanges(traces,samples,answers)
            numerics.arithmetic(*samples)
        for rows,arm,field,new in ((traces[1][1],11,3,1),(traces[0][1],-1,4,[]),
                                   (samples[0][3],1857,1,1),(samples[1][3],22,3,answers[1]),
                                   (samples[1][3],0,2,[0,1]),(samples[0][3],126,0,127)):
            row = next(r for r in rows if r[0]==arm)
            old = row[field]
            row[field] = new
            with self.subTest(arm=arm),self.assertRaises(AssertionError):
                numerics.exchanges(traces,samples,answers)
            row[field] = old

    def test_math_controls(self):
        tab = arithmetic.vocab()
        rows = b.load(arithmetic.ROT/"freeze.json")["rows"]
        data = (arithmetic.ROT/"host.raw").read_bytes()
        native = data[arithmetic.SIZE:]
        a,_ = arithmetic.rotated(native,rows,False,tab)
        self.assertEqual(a[9][0],rows[9]["host"])
        for pos in (0,8,12,16,20,24,24+4*(len(a[0][0])-1)):
            bad = bytearray(native)
            bad[pos] ^= 1
            with self.subTest(byte=pos),self.assertRaises(AssertionError):
                arithmetic.rotated(bad,rows,False,tab)
        phone = (arithmetic.ROT/"phone-0.raw").read_bytes()[:arithmetic.SIZE]
        for k in (0,4,8):
            bad = bytearray(phone)
            bad[k+71*384] ^= 4
            with self.subTest(angle=k),self.assertRaises(AssertionError):
                arithmetic.angles(data[:arithmetic.SIZE],bad)
        buf = bytearray((arithmetic.EXP/"phone-0.raw").read_bytes())
        first = [b.load(arithmetic.EXP/"freeze.json")["rows"][0]]
        for pos in (0,12,16,20,24,36,44,48+25*4+65536*4):
            buf[pos] ^= 1
            with self.subTest(exponential=pos),self.assertRaises(AssertionError):
                arithmetic.events(buf,first,tab)
            buf[pos] ^= 1
        raw = bytearray((arithmetic.TAIL/"phone-cross-0.raw").read_bytes())
        n, = struct.unpack_from("<i",raw)
        self.assertEqual(n,815)
        for pos in (8,12,16,20,24,32,36,40,48,52,56+4*415,len(raw)-1):
            raw[pos] ^= 1
            with self.subTest(tail=pos),self.assertRaises(AssertionError):
                arithmetic.long_reply(raw,tab)
            raw[pos] ^= 1

    def test_receivers(self):
        data = replay.read("receivers")
        with redirect_stdout(io.StringIO()):
            a,b = replay.receivers(data)
        self.assertEqual(a[255],(13,0,9,0,3,61,50,64,44,1,9))
        self.assertEqual(b[255],(29,0,18,3,8,94,81,100,64,2,22))
        self.assertEqual((a[111][:2],b[111][:2]),((11,0),(25,3)))
        self.assertEqual((a[144][:2],b[144][:2]),((0,1),(0,0)))
        self.assertEqual((a[256][:2],b[256][:2]),((12,0),(25,0)))
        self.assertEqual((a[257][:2],b[257][:2]),((1,0),(1,0)))
        for arm,field,v in ((-1,3,[1,0]),(-2,4,2),(0,4,0),(255,4,1),(255,2,[7]),
                            (1,0,87),(1,1,2),(1,2,[7,7]),(1,3,[0,1]),(1,4,1),(1,5,16),
                            (32,3,[1,float("nan")]),(256,5,18),(257,1,256)):
            j = next(i for i,row in enumerate(data) if row[:2]==[88,arm])
            bad = data.copy()
            bad[j] = data[j].copy()
            bad[j][field] = v
            with self.subTest(mask=arm,field=field),self.assertRaises(AssertionError):
                replay.receivers(bad)

    def test_interactions(self):
        data = replay.read("interactions")
        with redirect_stdout(io.StringIO()):
            a,b = replay.interactions(data)
        self.assertEqual(a,({1:5,2:7,3:1},1,61,61,[10,9,4,0,0],12,0))
        self.assertEqual(b,({1:11,2:11,3:6,4:1},7,87,87,[19,17,5,1,0],25,4))
        # A constant offset, one main effect, a pair, a triple and a fourth-order term.
        gaps = [(0.125+2*(i&1)+3*(i&3==3)+5*(i&7==7)+7*(i==15),0.0) for i in range(16)]
        self.assertEqual(replay.expansion(gaps),([1,17,41,81,137],8))
        for mask,col,value in ((255,3,[5,4]),(37,0,117),(37,1,36),(218,2,[7,7]),
                               (36,3,[0,float("inf")]),(219,4,2),(250,5,0)):
            j = next(i for i,r in enumerate(data) if r[:2]==[118,mask])
            bad = data.copy()
            bad[j] = data[j].copy()
            bad[j][col] = value
            with self.subTest(mask=mask,col=col),self.assertRaises(AssertionError):
                replay.interactions(bad)

    def test_repetition(self):
        table = name_scores.pieces(name_scores.REP/"pieces.txt")
        with redirect_stdout(io.StringIO()):
            name_scores.devices()
            rows,stats = name_scores.repetition("host",table)
        self.assertEqual(stats,[(100,50,33,0),(67,17,0,0),(97,47,33,3),(50,0,0,17),
                                (95,45,30,2),(53,3,2,16),(99,49,32,0),(93,43,27,1),(94,44,29,2)])
        raw = []
        for j in range(50):
            path = name_scores.REP/f"host-{j}.jsonl"
            raw.extend(list(map(json.loads,path.read_bytes().splitlines()))[:18])
        for i,k,v in ((0,0,"missing"),(0,1,1),(8,1,2),(3,2,raw[12][2]),(5,3,rows[1][0]),
                      (8,4,[7,7]),(15,5,""),(17,4,[2,7])):
            bad = raw.copy()
            bad[i] = raw[i].copy()
            bad[i][k] = v
            with self.subTest(row=i,column=k),self.assertRaises(AssertionError):
                name_scores.presentations(bad,table)

    def test_one_key(self):
        data = replay.read("one_key")
        vectors = (name_scores.KEY/"one_key.bin").read_bytes()
        pieces = name_scores.pieces(name_scores.KEY/"pieces.txt")
        with redirect_stdout(io.StringIO()):
            rows = name_scores.ordered(name_scores.devices())
            counts = name_scores.scores(vectors,rows)
            a,c = name_scores.single(rows,data,pieces)
        self.assertEqual(sum(counts[2,j,k,1] for j in (71,79) for k in (1,2)),1600)
        self.assertEqual(sum(counts[3,j,k,1] for j in (71,79) for k in (1,2)),639)
        self.assertEqual((counts[2,95,2,1],counts[2,95,1,1]),(800,780))
        keys = ("changed","matched","pairs","damage","gain","loss","correct","aligned","same direction")
        self.assertEqual([a[k] for k in keys],[232,88,3,22,9,60,603,653,549])
        self.assertEqual([c[k] for k in keys],[202,50,2,10,29,20,663,703,523])
        for i,k,v in ((1,0,2),(2,1,0),(4,2,data[2][2]),(4,4,0),(4,3,[3,2]),
                      (5,2,[2,7]),(5,3,[1,9]),(6,3,[float("nan"),0]),(6,4,1),(6,5,61)):
            bad = data.copy()
            bad[i] = data[i].copy()
            bad[i][k] = v
            with self.subTest(row=i,field=k),self.assertRaises(AssertionError):
                name_scores.single(rows,bad,pieces)
        for index in (3,1536,1792):
            bad = bytearray(vectors)
            bad[index] ^= 128
            with self.subTest(byte=index),self.assertRaises(AssertionError):
                name_scores.scores(bad,rows)

    def test_redirection(self):
        data = replay.read("redirect")
        with redirect_stdout(io.StringIO()):
            result = replay.redirect(self.rows,data,self.vocab)
        self.assertEqual(result,[(52,58,6,0,26),(84,81,1,4,31),(98,96,0,2,46),
                                 (64,74,14,4,24),(52,54,4,2,4),(98,51,0,47,4)])
        for k,new in ((0,1),(1,2),(2,data[3][2]),(3,[7,7]),(6,"")):
            bad = data.copy()
            bad[2] = data[2].copy()
            bad[2][k] = new
            with self.subTest(field=k),self.assertRaises(AssertionError):
                replay.redirect(self.rows,bad,self.vocab)
