"""Build the offline catalog and the static workbook. See Reproduce.md."""
import json
import textwrap
import zipfile
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.dimensions import ColumnDimension
from openpyxl.workbook.properties import CalcProperties
from openpyxl.worksheet.page import PageMargins
from catalog import HERE, OUT, NAME, LEGEND, ROUTE, DATE, load

NAVY, TEAL, INK, MUTED = "102D3E", "00685F", "143242", "3D5968"
ICE, WHITE = "F0F6F7", "FFFFFF"
TABS = {"Applications":"007467","Shortlist":"BE6529","Deployment":"36648E","Sources":"4C538D","Legend":"536978"}
SHADE = {
    "Experiment":("C3F1E2","005447"),"Partner":("FCE7BF","75440C"),
    "Removed":("F9DAD5","862F2A"),"Catalog":("EBF0F4","465D6B"),
    "Direct":("E4F5ED","15574D"),"Adjacent":("FAEBD6","774513"),
    "Search":("E3F0FC","234E74"),"Resolve":("EDE7FC","503988"),"Extend":("FCE2C9","7A4112")
}
APP = [
    ("id","ID",11),("application","Proposed application",45),("sector","Sector",25),
    ("status","Review",18),("path","Path",15),("fit","Workflow",16),("lever","Lever",17),
    ("buyer","Proposed buyer",30),("baseline","Current workflow and controls",45),
    ("source_data","Required inputs",46),("advantage","Why it could help",48),
    ("metric","Measure to test",42),("target","Hurdle",21),("reject","Reason to stop",44),
    ("guard","Additional checks and limits",67),("refs","Source keys",25),("related","Shared test IDs",26)
]
PICKS = [APP[0],APP[1],APP[3],APP[5],APP[7],("reason","Why this decision",45),
         APP[8],APP[11],APP[13],APP[14],APP[15]]
DEPLOY = [
    ("range","ID range",19),("sector","Sector",28),("host","Proposed host and sales channel",39),
    ("opportunity","Example and possible equipment removal",50),
    ("counterexample","Cheapest control and what stays",48),("measure","Measure in the field",41),("refs","Source keys",29)
]
SOURCES = [
    ("key","Key",11),("publisher","Publisher",32),("title","Source title  ·  open link",49),
    ("supports","What this source supports",57),("group","Register",22),
    ("used","Cited by ID or sector",34),("aliases","Same URL",18),("url","Full URL",64)
]
GUIDE = [("topic","Topic",22),("entry","Term",29),("meaning","How to read this catalog",101)]

def specs(data):
    a,h,d,s=data
    return [
        ("Applications","01   /   Moltar market opportunities",
         "One proposal per ID. Buyer and advantage are hypotheses. Filter the headers; match source keys on Sources.",
         APP,a,"C5",5),
        ("Shortlist","02   /   Decisions on the original nominations",
         "Experiment = supervised replay after permission. Partner = discuss with an owner. Removed = retain as a control.",
         PICKS,h,"C5",5),
        ("Deployment","03   /   Deployment by sector",
         "Examples are proposals. Verify the actual kit, content rights, replacement costs and workload on the buyer’s equipment.",
         DEPLOY,d,"C5",4),
        ("Sources","04   /   Reference library",
         "Select a title to open the original online. Keys with the same URL can document different details.",
         SOURCES,s,"B5",4),
        ("Legend","05   /   How to use this research",
         "Read-only reference  •  "+DATE+"  •  Proposed hurdles are untested. Use the offline HTML for arithmetic.",
         GUIDE, [dict(zip(("topic","entry","meaning"),row)) for row in LEGEND],"B5",3)
    ]

def font(color=INK,bold=False,size=11,link=False):
    return Font(name="Arial",size=size,bold=bold,color="FF"+color,underline="single" if link else None)

def fill(c):
    return PatternFill("solid",fgColor="FF"+c)

def paint(c,bg,fg=INK,bold=False,size=11,link=False,center=False):
    c.font=font(fg,bold,size,link)
    c.fill=fill(bg)
    c.alignment=Alignment(vertical="center",horizontal="center" if center else "left",
                          wrap_text=True,indent=0 if center else 1)

def lines(text,width):
    # Arial 11 pt; allow extra wrap space for the cell inset, long tokens and punctuation.
    return sum(max(1,len(textwrap.wrap(p,max(5,int((width-3)*.84)),break_on_hyphens=True)))
               for p in text.split("\n"))

def render_sheet(wb,config):
    name,title,note,fields,rows,frozen,span=config
    ws=wb.create_sheet(name)
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.sheet_properties.tabColor="FF"+TABS[name]
    ws.sheet_view.showGridLines=False
    ws.sheet_view.zoomScale=85 if name!="Legend" else 90
    ws.freeze_panes=frozen
    ws.print_title_rows="1:4"
    ws.page_setup.orientation="landscape"
    ws.page_setup.paperSize=ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth=3 if name=="Applications" else 2 if name in {"Shortlist","Sources"} else 1
    ws.page_setup.fitToHeight=0
    ws.page_margins=PageMargins(left=.3,right=.3,top=.45,bottom=.45,header=.2,footer=.2)
    ws.oddFooter.left.text="Moltar  /  "+name+"  •  "+DATE
    ws.oddFooter.right.text="&P / &N"
    for i,(_,label,width) in enumerate(fields,1):
        ws.column_dimensions[col(i)]=ColumnDimension(ws,index=col(i),width=width)
        c=ws.cell(4,i,label)
        paint(c,TEAL,WHITE,True,11)
        for y in [1,2,3]:
            paint(ws.cell(y,i),[NAVY,"D6EBEA",ICE][y-1])
    for n,t,bg,fg,size,h in [(1,title,NAVY,WHITE,18,42),(3,note,ICE,MUTED,11,39)]:
        ws.merge_cells(start_row=n,end_row=n,start_column=1,end_column=span)
        c=ws.cell(n,1,t)
        paint(c,bg,fg,n==1,size)
        ws.row_dimensions[n].height=h
    ws.row_dimensions[2].height=28
    ws.row_dimensions[4].height=37
    nav=["Legend","Applications","Shortlist","Deployment","Sources"] if name!="Legend" else ["Applications","Shortlist","Sources"]
    for i,dest in enumerate(nav,1):
        c=ws.cell(2,i,dest)
        if dest!=name:
            c.hyperlink=Hyperlink(ref=c.coordinate,location=f"'{dest}'!A1",tooltip="Open "+dest)
        paint(c,TEAL if dest==name else "D6EBEA",WHITE if dest==name else "07584F",True,10,dest!=name,True)
    for n,row in enumerate(rows,5):
        height=2
        for i,(key,_,width) in enumerate(fields,1):
            value=row[key]
            c=ws.cell(n,i,value or None)
            bg,fg=(WHITE if n%2 else "F2F7F8"),INK
            bold=key in {"id","key","application","entry","range"} or (key=="sector" and name=="Deployment")
            center=key in {"id","key","status","path","fit","lever","range"}
            if key in {"status","path","fit"}:
                bg,fg=SHADE[value]
                bold=True
            if key in {"id","key","range","topic"}:
                fg,bg,bold="005E58","E1F1EE",True
            if key=="target":
                fg,bg="714506","FEF4DA"
            if key=="refs":
                fg,bold="354B80",True
            link = key in {"title","url"}
            if link:
                c.hyperlink=row["url"]
                fg="095F94"
            paint(c,bg,fg,bold,10 if key in {"url","refs","related"} else 11,link,center)
            c.border=Border(bottom=Side(style="thin",color="FFD3DFE2"))
            if value:
                height=max(height,lines(value,width))
        ws.row_dimensions[n].height=height*16.5+13
        assert ws.row_dimensions[n].height < 405,(name,n,height)
    region="A4:"+col(len(fields))+str(len(rows)+4)
    table=Table(displayName="Market"+name,ref=region)
    table.tableStyleInfo=TableStyleInfo(name="TableStyleLight1",showFirstColumn=False,
                                       showLastColumn=False,showRowStripes=False,showColumnStripes=False)
    ws.add_table(table)
    ws.print_area="A1:"+region.split(":")[1]
    if name in {"Applications","Shortlist"}:
        ws.print_title_cols="A:B"

def workbook(data):
    wb=Workbook()
    wb.remove(wb.active)
    wb.properties.title=NAME
    wb.properties.creator="Moltar research"
    wb.properties.subject="Applications, review decisions, deployment examples and scoped citations"
    wb.calculation=CalcProperties(calcMode="auto",fullCalcOnLoad=False)
    for config in specs(data):
        render_sheet(wb,config)
    wb.save(OUT.with_suffix(".xlsx"))
    wb.close()

def roundtrip(data):
    path=OUT.with_suffix(".xlsx")
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert not any("externalLinks/" in n or "vbaProject" in n for n in archive.namelist())
    result={}
    # Verify visible text and links after serialization in both read modes.
    for mode in [False,True]:
        wb=load_workbook(path,data_only=mode)
        assert wb.sheetnames==list(TABS)
        for name,_,_,fields,rows,frozen,_ in specs(data):
            ws=wb[name]
            assert ws.freeze_panes==frozen and ws.max_row==len(rows)+4 and ws.max_column==len(fields)
            region=f"A4:{col(len(fields))}{len(rows)+4}"
            assert ws.tables["Market"+name].autoFilter.ref==region
            assert [c.value for c in ws[4]]==[f[1]for f in fields]
            assert all(c.data_type not in {"f","e"} for c in ws._cells.values())
            for n,r in enumerate(rows,5):
                for i,(key,_,width) in enumerate(fields,1):
                    c=ws.cell(n,i)
                    assert (c.value or "")==r[key],(name,n,key)
                    assert c.alignment.wrap_text and c.font.name=="Arial"
                    assert ws.row_dimensions[n].height>=lines(r[key],width)*16.5+12
                    if key in {"url","title"}:
                        assert c.hyperlink.target==r["url"]
            result[name]={"data_rows":len(rows),"filter":region,"frozen":frozen,
                          "max_height_pt":max(x.height for x in ws.row_dimensions.values())}
        wb.close()
    result.update(formulas=0,errors=0,modes=["standard","data_only"],checked="All data cells, source hyperlinks, table filters, panes and wrap allowances")
    return result

def html(data):
    a,h,d,b=data
    payload={"apps":a,"sectors":d,"sources":b,"route":ROUTE,"order":[r["id"] for r in h],
             "legend":[r for r in LEGEND if r[0] not in {"Purpose","Read","Edition"}]}
    raw=json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    template=(HERE/"explorer.template.html").read_text(encoding="utf-8")
    assert template.count("___DATA___")==1
    output=template.replace("___DATA___",raw)
    assert all(x not in output for x in ["/Users/","/private/","<script src","<link rel=\"stylesheet\""])
    path=OUT.with_suffix(".html")
    path.write_text(output,encoding="utf-8")
    check=path.read_text(encoding="utf-8").split('id="records" type="application/json">',1)[1].split("</script>",1)[0]
    assert json.loads(check)==json.loads(json.dumps(payload))

if __name__=="__main__":
    OUT.parent.mkdir(parents=True,exist_ok=True)
    data=load()
    workbook(data)
    print(roundtrip(data))
    html(data)
    print("Wrote static workbook and offline explorer.")
