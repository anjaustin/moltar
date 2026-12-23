"""Run in a clean private lab. CLI calls use JSON lines; no network server."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import subprocess as sp
import sys
from time import monotonic_ns as clock

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as p

r, t = p.r, p.t
OUT = r.OUT
HELPER = OUT.parent/"natural/device.py"
GEN = "LFM2-350M-Q4_0.gguf"
LIBS = ["libc++_shared.so","libggml.so","libggml-base.so","libggml-cpu.so","libllama.so"]
TOOLS = ["semantic","semantic-model","structured"]
RUNTIME = "2cce9fddb7064da34bf69a8539cebd8032713011"
CONTROL = [0,1,2,3,100,101,102,103]


def source():
    paths = ("PLAN.md","PROTOCOL.md","reserve.py","reader.c","semantic.h","store.c","main.c",
             "model.c","structured.c","Makefile","panel.py","test_semantic.py","trial.py","score.py",
             "../../toolchain.mk","../verification/pieces.c","../../memory/api_json.h",
             "../../memory/utf8.h","../../memory/prompt_builder.h")
    return {k:r.sha(HERE/k) for k in paths}


def build(lab):
    assert r.sha(HELPER)=="5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
    git = ["git","-C",r.ROOT/"research/llama.cpp"]
    assert sp.check_output(git+["rev-parse","HEAD"],text=True).strip()==RUNTIME
    assert not sp.check_output(git+["status","--porcelain"])
    assert r.sha(lab/GEN)=="8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"
    paths = [GEN,"host/bin/pieces","android-ndk-r27c/source.properties"]
    paths += [base+"/"+name for base in ("host/bin","android/bin","san") for name in TOOLS]
    paths += ["android/bin/"+name for name in LIBS]
    paths += ["host/bin/lib"+name+".0.dylib" for name in
              ("llama","ggml","ggml-base","ggml-blas","ggml-cpu","ggml-metal")]
    return {k:r.sha(lab/k) for k in paths}


def spec(data,lab):
    return dict(source=source(),build=build(lab),runtime=RUNTIME,helper=r.sha(HELPER),
                reserve=p.LOCK,structured=r.digest(p.signed(data)),
                sessions=[[k,r.digest(r.encoded([docs,qs]))] for k,docs,qs in p.sessions(data)],
                model=[r.digest(r.encoded(x)) for x in p.model(data)])


def utc():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def handset(lab,serial):
    sys.path.insert(0,str(HELPER.parent))
    import device
    visit = OUT/f"visit-{len(list(OUT.glob('visit-*')))}"
    device.OUT = visit
    d = device.Device(lab)
    assert d.serial==serial and not d.owner.exists()
    before = d.snapshot()
    assert not before["links"] and before["names"]=="4c176a8e6733138ef0804ac2a704568086643306c0e90e1ac8bfd9679cf4d07f"
    files = {name:lab/"android/bin"/name for name in TOOLS+LIBS}
    files[GEN] = lab/GEN
    staged = {k:r.sha(v) for k,v in files.items()}
    visit.mkdir()
    r.save(visit/"setup.json",dict(utc=utc(),staged=staged,freeze=r.sha(OUT/"freeze.json"),health=d.health_check()))
    secret = secrets.token_hex(24)
    dest = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before,dir=dest,secret=secret,serial=serial,
                 staged={**staged,"memory.db":None,"memory.db.lock":None})
    r.save(d.owner,d.cfg)
    try:
        for name,path in files.items():
            d.call("push",str(path),dest+"/"+name)
        d.remote("chmod 700 "+" ".join(TOOLS))
        assert d.inventory()==staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1]==b"6-7"
        yield d
    finally:
        assert not d.remote('''for pid in $(pidof semantic semantic-model structured); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
        d.cleanup()


class Machine:
    def __init__(self,lab,name,device=None):
        self.lab,self.name,self.phone = lab,name,device
        self.bin = lab/("san" if name=="san" else "host/bin")
        self.file = lab/(name+".db")
        self.out = OUT/name
        self.out.mkdir(exist_ok=True)

    def command(self,tool):
        arg = {"semantic":"memory.db","semantic-model":GEN,"structured":""}[tool]
        if self.phone:
            return [*self.phone.adb,"shell","-T",self.phone.script(f"exec taskset c0 ./{tool} {arg}")]
        return [self.bin/tool]+([self.file if arg=="memory.db" else self.lab/arg] if arg else [])

    def snapshot(self):
        return self.phone.remote("cat memory.db") if self.phone else self.file.read_bytes()

    @contextmanager
    def process(self,tool):
        with (self.lab/(self.name+".stderr")).open("ab") as log:
            with sp.Popen(self.command(tool),stdin=sp.PIPE,stdout=sp.PIPE,stderr=log) as proc:
                try:
                    yield proc
                finally:
                    proc.stdin.close()
                    assert not proc.stdout.read() and proc.wait(timeout=60)==0

    @staticmethod
    def line(proc):
        raw = proc.stdout.readline()
        assert raw, "unexpected end of native output"
        return json.loads(raw)

    def request(self,proc,obj):
        wire = r.encoded(obj)
        wall = clock()
        proc.stdin.write(wire)
        proc.stdin.flush()
        result = self.line(proc)
        first = clock()-wall
        assert "error" not in result
        if obj["op"]=="ask":
            assert set(result)=={"answer"} and result["answer"]
            meta = self.line(proc)
            result.update(meta,first_ns=first,complete_ns=clock()-wall)
        elif obj["op"]=="inspect":
            result["source"] = r.digest(result["source"])
        return result

    def memory(self,data):
        for name,docs,questions in p.sessions(data):
            dest = self.out/(name+".json")
            state = self.phone.health_check() if self.phone else None
            with self.process("semantic") as proc:
                start = self.line(proc)
                saved = [self.request(proc,obj) for obj in docs]
            raw = self.snapshot()
            with self.process("semantic") as proc:
                end = self.line(proc)
                replies = {g:[self.request(proc,obj) for obj in qs] for g,qs in questions.items()}
                loaded = [self.request(proc,t.inspect(obj["id"])) for obj in docs]
            assert self.snapshot()==raw
            r.save(dest,dict(state=state,start=start,end=end,writes=saved,loaded=loaded,
                             digest=r.digest(raw),size=len(raw),replies=replies))
            print(self.name,name,"published/reloaded",len(saved),"questions",sum(map(len,questions.values())),flush=True)

    def structured(self,data):
        raw = sp.check_output(self.command("structured"),input=p.signed(data))
        with (self.out/"structured.txt").open("xb") as f:
            f.write(raw)
        assert [list(map(int,line.split())) for line in raw.splitlines()]==[p.answers(xs) for xs in p.inputs(data)]

    def model(self,data):
        queries = list(p.model(data))
        active = CONTROL if self.name=="san" else list(range(len(queries)))
        todo = [i for i in active if not (self.out/f"draft-{i}.json").exists()]
        if not todo:
            return
        with self.process("semantic-model") as proc:
            assert self.line(proc)=={"ready":True}
            for i in todo:
                state = self.phone.health_check() if self.phone else None
                b = r.encoded(queries[i])
                tokens,raw,first = [],bytearray(),None
                start = clock()
                proc.stdin.write(b)
                proc.stdin.flush()
                while True:
                    line = self.line(proc)
                    if isinstance(line,dict):
                        complete = clock()-start
                        break
                    token,content = line
                    tokens.append(token)
                    raw.extend(bytes.fromhex(content))
                    if first is None and raw:
                        try:
                            raw.decode()
                        except UnicodeDecodeError:
                            continue
                        first = clock()-start
                assert line["eog"] in (2,7) and not {2,7}.intersection(tokens)
                r.save(self.out/f"draft-{i}.json",dict(line,i=i,state=state,tokens=tokens,
                       answer=raw.decode(),first_ns=first,complete_ns=complete))
                if i%20==19:
                    print(self.name,i+1,"EOG",flush=True)


def table(lab):
    ids = set()
    for path in OUT.glob("*/draft-*.json"):
        row = r.load(path)
        ids.update(row["prompt"]+row["tokens"]+[row["eog"]])
    with (OUT/"pieces.txt").open("xb") as f:
        sp.run([lab/"host/bin/pieces",lab/GEN],input=" ".join(map(str,sorted(ids))).encode(),
               stdout=f,stderr=sp.PIPE,check=True)


def inventory():
    return {str(file.relative_to(OUT)):r.sha(file) for file in OUT.rglob("*")
            if file.is_file() and file!=OUT/"records.lock"}


if __name__=="__main__":
    assert __debug__
    cmd,folder,*args = sys.argv[1:]
    lab = Path(folder).resolve()
    data = p.panels(lab/"drop_dataset.zip")
    cfg = spec(data,lab)
    if cmd=="freeze":
        r.save(OUT/"freeze.json",dict(cfg,utc=utc()))
    meta = r.load(OUT/"freeze.json")
    assert all(meta[k]==v for k,v in cfg.items())
    print(r.sha(OUT/"freeze.json"),flush=True)
    if cmd in ("host","san","phone"):
        with_phone = cmd=="phone"
        def run(dev):
            machine = Machine(lab,cmd,dev)
            if not (machine.out/"structured.txt").exists():
                machine.structured(data)
            if not (machine.out/"fee4.json").exists():
                machine.memory(data)
            machine.model(data)
        if with_phone:
            with handset(lab,args[0]) as phone:
                run(phone)
        else:
            run(None)
    elif cmd=="seal":
        assert all(len(list((OUT/g).glob("draft-*.json")))==n for g,n in zip(("host","phone","san"),(200,200,8)))
        table(lab)
        r.save(OUT/"records.lock",inventory())
        print(r.sha(OUT/"records.lock"))
    else:
        assert cmd=="freeze"
