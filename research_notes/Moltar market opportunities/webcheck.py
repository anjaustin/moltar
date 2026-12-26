"""Use an isolated Chromium process on the generated local file, with all network disabled."""
import argparse
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
from catalog import HERE, OUT, load

def check(page, capture):
    apps,reviewed,sectors,sources=load()
    def fit():
        return page.evaluate("document.documentElement.scrollWidth - innerWidth")
    def visible(n):
        assert page.locator("#cards>.record:not([hidden])").count()==n
        assert page.locator("#count").inner_text()==f"{n} of 285 applications"
    def snap(name):
        if capture:
            page.screenshot(path=str(capture/(name+".png")))
    page.goto(OUT.with_suffix(".html").as_uri())
    assert fit()==0
    visible(285)
    snap("desktop")
    expected=[r["id"]for r in apps]
    assert page.locator(".record").evaluate_all("els=>els.map(e=>e.id)")==expected
    actual=page.locator(".record").evaluate_all("els=>els.map(e=>[e.textContent,[...e.querySelectorAll('.refs a')].map(a=>a.getAttribute('href'))])")
    refs={s["key"]:s for s in sources}
    for r,(text,links) in zip(apps,actual):
        for key in ("id","sector","application","buyer","path","fit","lever","baseline","advantage","source_data","metric","target","reject","guard","reason"):
            assert r[key] in text,(r["id"],key)
        assert links==[refs[k]["url"] for k in r["refs"].split(",")]
        for k in r["refs"].split(","):
            assert refs[k]["supports"] in text
    for field,value,n in [("path","Resolve",13),("path","Extend",12),("path","Search",260),
                          ("fit","Direct",237),("fit","Adjacent",48),("lever","Privacy",27),
                          ("status","Removed",10),("status","Partner",7)]:
        page.select_option("#"+field,value);visible(n);page.click("#reset")
    page.click("#reviewed");visible(20)
    page.select_option("#fit","Adjacent");visible(6)
    page.select_option("#sector","Environment and parks");visible(1)
    page.select_option("#path","Search");visible(1)
    page.fill("#q","lidar 3dep");visible(1)
    page.fill("#q","no-such-application-99999");visible(0)
    assert page.locator("#empty").is_visible()
    page.click("#clear");visible(285)
    page.click("#first");visible(3)
    assert page.locator(".record:not([hidden])").evaluate_all("els=>els.map(e=>e.id)")==[r["id"]for r in reviewed[:3]]
    page.click("#M001>summary");page.click("#M001 .refs summary")
    assert page.locator("#M001 .refs a").first.is_visible()
    page.click('#M001 a[href="#M108"]');visible(1)
    assert page.locator("#M108[open]").count()==1
    page.click("#reset");visible(285)
    page.fill("#q","CAMIS");visible(1)
    assert page.locator("#M229").is_visible()
    page.click('[data-view="sources"]')
    assert page.locator("#sourceList>.source").count()==489
    assert page.locator("#sourceList a").evaluate_all("els=>els.map(a=>a.getAttribute('href'))")==[s["url"] for s in sources]
    page.fill("#sourceQ","C34");assert page.locator("#sourceList>.source:not([hidden])").count()==1
    page.fill("#sourceQ","zz-no-such-query");assert page.locator("#emptySources").is_visible()
    page.click("#clearSources")
    page.click('[data-view="deploy"]')
    assert page.locator("#sectorList>.block").count()==19
    for s,block in zip(sectors,page.locator("#sectorList>.block").all()):
        assert all(s[k] in block.text_content() for k in ("sector","host","opportunity","measure","counterexample"))
        assert block.locator("a").evaluate_all("els=>els.map(a=>a.getAttribute('href'))")==[refs[k]["url"]for k in s["refs"].split(",")]
    page.click('[data-index="1"]');visible(15)
    page.click("#reset")
    page.click("#ratioBtn")
    assert page.input_value("#base")==page.input_value("#local")==""
    page.fill("#base","49.5")
    assert page.locator(".ceiling strong").all_inner_texts()==["4.95","0.495","0.0495"]
    page.fill("#local","0.495");assert "100×." in page.inner_text("#message")
    page.fill("#local","0.0495");assert "1,000×." in page.inner_text("#message")
    page.fill("#local","0.04950000001");assert "100×." in page.inner_text("#message")
    page.select_option("#unit","USD");assert page.input_value("#base")==page.input_value("#local")==""
    page.fill("#base",".1")
    assert page.locator(".ceiling strong").all_inner_texts()==["0.01","0.001","0.0001"]
    for value in ["0","-10","1x","1e4"]:
        page.fill("#base",value)
        assert page.locator("#message.error").is_visible()
    page.click("#clearCalc")
    page.keyboard.press("Escape")
    page.click("#guideBtn")
    assert "Separate typed prototype" in page.inner_text("#guide")
    page.keyboard.press("Escape")
    assert not page.locator("dialog[open]").count()
    for ident in ["M001","M090","M175","M094","M283"]:
        page.goto(OUT.with_suffix(".html").as_uri()+"#"+ident)
        page.wait_for_selector("#"+ident+"[open]")
        visible(1)
        page.click("#reset")
    overflow={}
    for width in (768,390,320):
        page.set_viewport_size({"width":width,"height":844})
        page.reload()
        visible(285)
        gaps=[fit()]
        if width==390:snap("mobile")
        if width<761:
            page.click("#filters>summary")
        page.select_option("#fit","Adjacent");visible(48);gaps.append(fit())
        page.click("#reset")
        page.evaluate("document.querySelectorAll('#cards details').forEach(el=>el.open=true)")
        gaps.append(fit())
        page.click('[data-view="deploy"]')
        page.evaluate("document.querySelectorAll('#sectorList details').forEach(el=>el.open=true)")
        gaps.append(fit())
        page.click('[data-view="sources"]')
        gaps.append(fit())
        for d,b in (("guide","guideBtn"),("ratio","ratioBtn")):
            page.click("#"+b)
            gaps.append(page.locator("#"+d).evaluate("el=>el.scrollWidth-el.clientWidth"))
            page.keyboard.press("Escape")
        assert not any(gaps),(width,gaps)
        overflow[width]=max(gaps)
    return {"app_content_and_scoped_links":285, "deployment_content_and_links":19, "library_links":489,
            "horizontal_overflow_px":overflow, "desktop_width":1366,
            "checks":"Status, sector, path, workflow, lever, combined search, zero matches, reset, source search, navigation, five report deep links, related ID, disclosures, calculator blank/invalid/zero/decimal/thresholds/unit reset, dialogs and Escape."}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens",type=Path,help="Existing local directory for optional visual QA only")
    args=parser.parse_args()
    errors=[]; network=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        ctx=browser.new_context(offline=True,viewport={"width":1366,"height":900},service_workers="block")
        page=ctx.new_page()
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("request",lambda r:network.append(r.url) if not r.url.startswith("file:") else None)
        result=check(page,args.screens)
        result.update(chromium=browser.version,network_requests=len(network),page_errors=len(errors))
        browser.close()
    assert not errors and not network,(errors,network)
    (HERE/"webchecks.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(result)
