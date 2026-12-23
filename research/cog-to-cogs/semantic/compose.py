"""Apply the delivery hook to the exact frozen CLI, keeping old builds intact."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def generate():
    def edit(name, pairs):
        text = (HERE/name).read_text()
        for a, b in pairs:
            assert text.count(a) == 1, a
            text = text.replace(a, b)
        return text

    yield "store3.c", edit("store.c", [("0x314d534d", "0x334d534d")])
    yield "main3.c", edit("main.c", [
        ("static void ask(const char *id,", '#include "verify.h"\n\nstatic void ask(int explain, const char *id,'),
        ("    long long end = now();", """    if (!verified(&memory,id,&q,&r))
        r = (result){.decision="defer",.answer="I need more information."};
    if (explain) render(&q,&r);
    long long end = now();"""),
        ('if (!strcmp(op,"ask") &&', 'if ((!strcmp(op,"ask") || !strcmp(op,"explain")) &&'),
        ("ask(id,text,start)", 'ask(!strcmp(op,"explain"),id,text,start)'),
    ])


if __name__ == "__main__":
    assert __debug__
    for name, text in generate():
        (Path(sys.argv[1])/name).write_text(text)
