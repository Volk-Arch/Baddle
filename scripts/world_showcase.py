"""Package only the offline exhibits, without world state, the engine, Python or local media."""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import zipfile


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs=[]

    def handle_starttag(self,tag,attrs):
        if tag=="a":
            self.refs.append(dict(attrs)["href"])


def package(root):
    atlas=root/"Atlas.html"
    nav=Links()
    nav.feed(atlas.read_text(encoding="utf8"))
    files=[atlas,root/"example/City.jpg",root/"example/Night.jpg"]
    for name in nav.refs:
        path=(root/name).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in (".mp4",".html"):
            raise ValueError("Unexpected file in exhibit")
        files.append(path)
    for name in ("home","screen","street","garage","car","track","library","terminal","bench","school",
                 "lab","workshop","park","night"):
        for ending in ("-view.jpg","-top.jpg",".png"):
            files.append(root/"example"/"atlas"/(name+ending))
    for name in ("Life","Terminal"):
        facts=json.loads((root/"example"/(name+".json")).read_text(encoding="utf8"))
        if not (facts["complete"] or facts.get("stopped")):
            raise ValueError("Incomplete experiment: "+name)
    report=json.loads((root/"example"/"accuracy.json").read_text())
    evidence=json.loads((root/"example"/"single"/"evidence.json").read_text())
    if [m["code"] for m in evidence["moves"]]!=[m["code"] for m in report["moves"]]:
        raise ValueError("Video recovery differs from the bench")
    files.append(root/"example"/"Bench-camera.mp4")
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(root) or not p.stat().st_size:
            raise ValueError(p)
    out=root/"Baddle-Showcase.zip"
    with zipfile.ZipFile(out.with_suffix(".part"),"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files:
            z.write(p,p.relative_to(root).as_posix())
        z.writestr("README.txt","Распакуйте архив целиком и откройте Atlas.html в браузере.\r\n"
                   "Начните с 71-секундного фильма. В записях можно переключать камеры, выбирать события и детали.\r\n"
                   "Здесь только автономные записи. Полный views.bin, движок, файлы памяти и программы остаются у автора.\r\n")
    with zipfile.ZipFile(out.with_suffix(".part")) as z:
        broken=z.testzip()
        if broken:
            raise ValueError(broken)
    out.with_suffix(".part").replace(out)
    print(len(files)+1,"files",round(out.stat().st_size/2**20,1),"MiB")


if __name__=="__main__":
    package(Path(sys.argv[1]).resolve())
