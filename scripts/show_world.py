"""Produce a silent 720p exhibit from this observation, the camera-only service test and Godot flyovers."""
from __future__ import annotations

import argparse
import base64
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from world.terminal import face

FPS=24
W,H=1280,720
INK="#091923"
SURFACE="#132c37"
MINT="#79e6c1"
GOLD="#ffca82"
PALE="#f2f7f6"
DIM="#a8c0c5"
COLORS=("#71ecd1","#8ebeff","#ffbf83","#dfafff")
NAMES=("RAM","SSD","COOL","CELL")


def say(canvas,pos,string,size=22,color=PALE,bold=False):
    ImageDraw.Draw(canvas).text(pos,string,font=face(size,bold),fill=color,anchor="lt")


def plate(canvas,xy,fill=SURFACE,r=14):
    ImageDraw.Draw(canvas).rounded_rectangle(xy,r,fill=fill)


def arrow(canvas,origin,destination):
    pen=ImageDraw.Draw(canvas)
    start,end=map(lambda p:(int(44+p[0]*1.08),int(124+p[1]*1.08)),(origin,destination))
    sign=1 if end[0]>start[0] else -1
    pen.line((start,end),fill=INK,width=8)
    pen.line((start,end),fill=GOLD,width=4)
    pen.polygon([end,(end[0]-sign*17,end[1]-10),(end[0]-sign*17,end[1]+10)],fill=GOLD)


def frame(title,aside):
    page=Image.new("RGB",(W,H),INK)
    say(page,(42,37),"B   /   W",25,MINT,True)
    say(page,(172,33),title,30,PALE,True)
    say(page,(936,39),aside,18,GOLD,True)
    ImageDraw.Draw(page).line((42,89,1238,89),fill="#2b4851",width=2)
    return page


def image(raw):
    with Image.open(BytesIO(raw)) as im:
        return im.convert("RGB")


def put(page,src,x,y,width):
    page.paste(src.resize((width,width*9//16),Image.Resampling.LANCZOS),(x,y))


class Editor:
    def __init__(self,out,fly,example):
        self.fly=fly
        self.example=example
        self.stats=json.loads((example/"Life.json").read_text(encoding="utf8"))
        self.service=json.loads((example/"Service.html").read_bytes().split(b'id="rw-record">')[1].split(b"</script>")[0])
        self.report=json.loads((example/"accuracy.json").read_text(encoding="utf8"))
        self.moves=self.service["service"]["moves"]
        assert len(self.moves)==8 and self.report["count"]==8
        self.holds=self.stats["episodes"][:2]
        assert len(self.holds)==2 and self.holds[0]["code"]==self.holds[1]["code"]==1
        self.exit=next(e[0] for e in self.stats["highlights"] if e[1]=="Улица")
        self.timeline={}
        with (out/"timeline.jsonl").open(encoding="utf8") as log:
            for _ in range(self.exit+65):
                row=json.loads(next(log))
                self.timeline[row["n"]]=row
        self.raw=(out/"views.bin").open("rb")

    @lru_cache(maxsize=6)
    def views(self,n):
        row=self.timeline[n]
        self.raw.seek(row["offset"])
        return [image(self.raw.read(k)) for k in row["sizes"]]

    def intro(self,index):
        titles=[
            ("01    /    BADDLE WORLD","Что он сделает сам?","Город с физикой, предметами и сменой дня и ночи"),
            ("ЭКСПЕРИМЕНТ    /    БЕЗ ОПЕРАТОРА","Тело с восемью моторами","На входе две картинки, звук и показания тела. Маршрут не задан."),
            ("02    /    НЕЗАВИСИМЫЙ ТЕСТ СТЕНДА","А можно собрать обратно?","Сценарий снимает четыре модуля. REWIND наблюдает по верхней камере."),
            ("BADDLE WORLD    /    REWIND","Вернитесь к любому моменту","Откройте Atlas.html и выберите «Жизнь Baddle» или «REWIND · Сборка».")]
        section=index//120
        with Image.open(self.fly/f"{index:04}.jpg") as src:
            page=src.convert("RGB")
        a,b,c=titles[section]
        plate(page,(38,485,1242,684),INK,18)
        say(page,(71,512),a,18,MINT,True)
        say(page,(67,548),b,48,PALE,True)
        say(page,(71,627),c,25,DIM)
        return page

    def subject(self,chapter,k,count):
        if chapter==0:
            n=1+int(k*69/count)
            title,detail="Первое касание и захват","Верхняя камера REWIND  •  Метки событий из журнала симулятора"
            subtitle="Мяч в захвате на двух последовательных кадрах. Это 0,2 с симуляции."
            large=1
        elif chapter==1:
            ep=self.holds[1]
            n=ep["start"]-11+int(k*44/count)
            title,detail="Второй захват того же мяча","Замедленный показ  •  Левый глаз справа вверху"
            duration=(ep["last"]+1-ep["start"])/10
            subtitle=(f"Смещение {ep['distance']*100:.0f} см за {duration:.1f} с захвата. "
                      "Взгляд направлен вверх. Намерение не установлено.").replace(".",",",1)
            large=0
        else:
            n=self.exit-30+int(k*65/count)
            title,detail="Из дома на улицу","Камера меняется при пересечении границы зоны"
            subtitle="При приближении сработала автоматическая дверь. Оператор не управлял движением."
            large=0
        row=self.timeline[n]
        page=frame(title,f"НАБЛЮДЕНИЕ     /     #{n:05}")
        src=self.views(n)
        put(page,src[large],44,124,864)
        put(page,src[2],932,124,304)
        say(page,(933,315),"ЛЕВЫЙ ГЛАЗ",17,MINT,True)
        plate(page,(932,363,1236,610))
        body=row["stats"]["body"]
        held=row["held"]==1
        say(page,(953,386),"МЯЧ В ЗАХВАТЕ" if held else "ЗАХВАТ СВОБОДЕН",20,GOLD if held else DIM,True)
        for i,(label,value) in enumerate([("Давление",body["touch"]),("Сжатие",body["grip"]),("Вылет",body["reach"])]):
            y=437+i*54
            say(page,(953,y),label,18)
            say(page,(1146,y),f"{value:.0%}",18,PALE,True)
            plate(page,(953,y+28,1211,y+32),"#304b53",2)
            if value>.001:
                plate(page,(953,y+28,953+int(value*258),y+32),GOLD if i==1 else MINT,2)
        say(page,(44,634),subtitle,23,PALE,True)
        say(page,(45,680),detail,18,DIM)
        return page

    @lru_cache(maxsize=4)
    def overhead(self,n):
        return image(base64.b64decode(self.service["frames"][n-1]["views"][1]))

    def service_page(self,n,restoring=False,paused=False):
        page=frame("Обратная сборка" if restoring else "Разборка по сценарию",f"REWIND     /     КАДР {n:03}")
        put(page,self.overhead(n),44,124,864)
        data=self.service["service"]
        visible=data["tags"][str(n)]
        order=list(reversed(self.moves[:4])) if restoring else self.moves[:4]
        moved=self.moves[4:] if restoring else self.moves[:4]
        k=sum(m["confirmed"]<=n for m in moved)
        say(page,(937,130),"ПОРЯДОК СБОРКИ" if restoring else "ПОРЯДОК СНЯТИЯ",18,MINT,True)
        for j,m in enumerate(order):
            code=m["code"]
            tag=visible.get(str(code))
            color=COLORS[code-1]
            y=181+j*83
            plate(page,(933,y,1235,y+72),"#203d46" if j==k else SURFACE,9)
            say(page,(951,y+15),f"0{j+1}     {NAMES[code-1]}",23,color,True)
            msg=("На месте" if math.dist(tag,m["origin"])<=10 else "Смещён") if tag else "Метка закрыта"
            say(page,(951,y+44),msg,17,DIM)
        say(page,(938,539),"МЕТОК В КАДРЕ",18,DIM,True)
        say(page,(936,567),str(len(visible))+" / 4",32,MINT,True)
        if paused:
            arrow(page,order[0]["target"],order[0]["origin"])
            caption="С чего начать? Последним сняли RAM. Его исходное место видно на записи."
            info="Стрелка соединяет две наблюдаемые позиции. Путь за закрывающей метку кистью неизвестен."
        elif not restoring:
            caption="Камера читает метку на каждом модуле и ждёт три устойчивых кадра."
            info="Закрытую деталь REWIND помечает как невидимую."
        elif k<4:
            caption="Для возврата манипулятор использует позиции с камеры в обратном порядке."
            info="Камера откалибрована. Приводы сообщают о положении кисти и контакте."
        else:
            caption="Все четыре модуля на месте."
            info="Сверка с координатами мира выполняется после завершения сборки."
        say(page,(44,634),caption,23,PALE,True)
        say(page,(45,680),info,18,DIM)
        return page

    def score(self):
        page=frame("Проверка после сборки","СТЕНД     /     4 МОДУЛЯ")
        put(page,self.overhead(1),44,127,574)
        put(page,self.overhead(len(self.service["frames"])),660,127,574)
        say(page,(44,463),"ДО РАЗБОРКИ",18,MINT,True)
        say(page,(660,463),"ПОСЛЕ ВОЗВРАТА",18,MINT,True)
        for j,v in enumerate(self.report["rest_error_mm"]):
            x=44+j*300
            plate(page,(x,513,x+284,624))
            say(page,(x+20,531),NAMES[j],18,COLORS[j],True)
            say(page,(x+20,562),f"{v:.2f} мм".replace(".",","),32,PALE,True)
        say(page,(45,658),"Отклонение центров от начальных позиций в этом испытании. Разборку выполнял стенд.",22,DIM)
        return page

    def frames(self):
        for k in range(240):
            yield self.intro(k)
        for section,seconds in enumerate((7,7,6)):
            for i in range(FPS*seconds):
                yield self.subject(section,i,FPS*seconds)
        for k in range(240,360):
            yield self.intro(k)
        for n in range(1,269):
            yield self.service_page(n)
        freeze=self.service_page(268,True,True)
        for _ in range(FPS*4):
            yield freeze
        for n in range(269,len(self.service["frames"])+1):
            yield self.service_page(n,True)
        summary=self.score()
        for _ in range(FPS*5):
            yield summary
        for k in range(360,480):
            yield self.intro(k)

    def produce(self,dest):
        encoder=shutil.which("ffmpeg")
        if not encoder:
            raise RuntimeError("ffmpeg not found")
        target=dest.with_suffix(".partial.mp4")
        cmd=[encoder,"-y","-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720",
             "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","17",
             "-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
        try:
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for n,src in enumerate(self.frames(),1):
                    proc.stdin.write(src.tobytes())
                proc.stdin.close()
                if proc.wait()!=0:
                    raise RuntimeError("ffmpeg failed")
            target.replace(dest)
            print(n,"frames",round(n/FPS,2),"s",dest.stat().st_size,"bytes")
        finally:
            self.raw.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experience",type=Path)
    parser.add_argument("flyover",type=Path)
    parser.add_argument("example",type=Path)
    args=parser.parse_args()
    editor=Editor(args.experience,args.flyover,args.example)
    editor.produce(args.example/"Baddle-World.mp4")
