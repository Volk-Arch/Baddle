"""The in-world reading terminal. Keyboard contacts in, screen pixels and speaker samples out."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from world.web_reader import ReaderError, solar_movies

RU = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
EN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ-._/:?="
SIGNS = "0123456789.-/_:?=+ "
READER = Path(__file__).with_name("web_reader.py")


def key_contacts(query):
    if not query.startswith("@"):
        return ()
    return tuple(int(code) for code in query[1:].split(",")[:16] if code.isdecimal() and len(code) <= 2 and int(code)<75)


def decode_movie(folder, env):
    # Only silent Ogg or WebM input of known provenance. Fixed input file, no streams, playlists or shell.
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError("Нужен FFmpeg")
    with (folder / "input.video").open("rb") as video:
        kind = "ogg" if video.read(4)==b"OggS" else "matroska"
    options = [exe, "-v","error","-nostdin","-threads","1","-max_alloc","67108864",
               "-protocol_whitelist","file","-f",kind,"-i","input.video","-map","0:v:0",
               "-an","-sn","-dn","-t","90","-vf",
               "fps=10,scale=416:234:force_original_aspect_ratio=decrease,pad=416:234:(ow-iw)/2:(oh-ih)/2",
               "-threads","1","-q:v","5","-frames:v","900","%04d.jpg"]
    subprocess.run(options,env=env,cwd=folder,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL,check=True,timeout=20)
    clips = [p.read_bytes() for p in sorted(folder.glob("*.jpg"))]
    if not clips:
        raise ValueError("Пустой ролик")
    return clips


def request(job):
    """Single-use reader process. The client API never runs page code or sends a browser profile."""
    with tempfile.TemporaryDirectory(prefix="baddle-reader-") as tmp:
        folder = Path(tmp)
        env = {k:os.environ[k] for k in ("SystemRoot","WINDIR","SYSTEMROOT","LANG") if k in os.environ}
        env.update({"TMP":tmp,"TEMP":tmp,"TMPDIR":tmp})
        if job["action"] == "search":
            for name in ("BADDLE_GOOGLE_KEY","BADDLE_GOOGLE_CX"):
                if name in os.environ:
                    env[name]=os.environ[name]
        proc = subprocess.run([sys.executable,"-I","-B",str(READER.resolve())],
                              input=json.dumps(job).encode("ascii"),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                              cwd=folder,env=env,timeout=32 if job["action"] in ("solar","clip") else 20,check=True)
        result = json.loads(proc.stdout)
        if result.get("ready"):
            return dict(movie=decode_movie(folder,env), item=job)
        return result


def speak(text):
    from speech import mouth
    if not mouth.available():
        return dict(error="Нет локального голоса")
    sr,wave = mouth.synthesize(" ".join(text.split())[:260])
    if sr != 22050:
        from scipy.signal import resample
        wave = resample(wave, round(len(wave)*22050/sr))
    return dict(speech=(np.clip(wave,-1,1)*28500).astype("<i2").tobytes())


@lru_cache(maxsize=16)
def face(size,bold):
    fonts = [Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/("segoeuib.ttf" if bold else "segoeui.ttf"),
             Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
             Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
    for path in fonts:
        if path.is_file():
            return ImageFont.truetype(str(path),size)
    return ImageFont.load_default(size=size)


def wrap_lines(text):
    row = " ".join(text.split())[:18000]
    font = face(29,False)
    result = []
    while row:
        low,high = 1,min(96,len(row))
        while low < high:
            mid=(high+low+1)//2
            if font.getlength(row[:mid])<=719:
                low=mid
            else:
                high=mid-1
        space = row.rfind(" ",0,low+1)
        n = space if space>0 and low<len(row) else low
        result.append(row[:n])
        row=row[n:].lstrip()
    return result


def pack_jpg(image):
    with BytesIO() as out:
        image.save(out,format="JPEG",quality=88)
        return out.getvalue()


def source_books(root):
    library=[]
    for folder in (root/"media",root/".local"):
        path=folder/"books.json"
        if not path.is_file():
            continue
        try:
            pages=json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(pages,list):
                for item in pages[:256]:
                    if isinstance(item,dict) and isinstance(item.get("title"),str) and isinstance(item.get("page"),str):
                        library.append(dict(title=item["title"][:80],text=item["page"][:18000],
                                            brief=" ".join(item["page"].split())[:100],source="Книги",action="book"))
        except (OSError,ValueError):
            continue
    return library


def local_reels(root):
    entries=[]
    for name,folder in (("Кисть и кубик",root/"media"),("Мастерская",root/"media"/"service"),
                        ("Мой фильм",root/".local"/"film")):
        if (folder/"000.jpg").is_file():
            entries.append(dict(action="local",title=name,brief="Локальная запись",directory=folder))
    return entries


class Terminal:
    def __init__(self,root,online=False,saved=None,*,feed=False):
        self.online = online
        self.root = Path(root)
        self.books = source_books(self.root)
        self.reels = local_reels(self.root)
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix="reader")
        self.future = None
        self.job_id = self.epoch = 0
        self.ready = 0.
        self.limits = {}
        self.provider = ""
        self.query = ""
        self.english = False
        self.movie = []
        self.playing = False
        self.index = 0
        self.audio = b""
        self.reset_audio = False
        self.stack = []
        self.dirty = True
        self.notice = ""
        self.request_count = 0
        self.received = self.key_presses = self.voices = self.screenings = 0
        self.last_source = ""
        self.feed=bool(online and feed)
        self.feed_wait=self.feed_turn=self.feed_requests=self.feed_received=0
        self.feed_speak=False
        self.source = ""
        self.page = {}
        self.select(dict(source="Библиотека",items=self.books),remember=False)
        if saved:
            self.feed=self.feed and saved.get("feed",True)
            self.query=saved["keys"][:64]
            self.english=bool(saved["english"])
            if saved.get("read"):
                self.select(saved["read"],remember=False)
                self.index=min(saved["index"],max(0,self.length()-1))

    def close(self):
        self.executor.shutdown(wait=False,cancel_futures=True)

    def counters(self):
        return dict(presses=self.key_presses,requests=self.request_count,received=self.received,
                    voices=self.voices,screenings=self.screenings,provider=self.last_source,
                    feed_requests=self.feed_requests,feed_received=self.feed_received)

    def save(self):
        # No cookies, worker input, remote media, HTTP state or credentials in the bundle.
        read = None
        if self.page.get("text"):
            read = {k:self.page[k] for k in ("source","title","text","url") if k in self.page}
        return dict(keys=self.query,english=self.english,index=self.index,read=read,feed=self.feed)

    def length(self):
        if self.movie:
            return len(self.movie)
        return len(self.paragraphs) if self.paragraphs else len(self.page.get("items",[]))

    def select(self,page,remember=True):
        if remember:
            self.stack.append((self.page,self.index))
            self.stack=self.stack[-12:]
        self.page=page
        self.index=0
        self.source=page["source"]
        self.movie=[]
        self.playing=False
        self.paragraphs=[]
        text=page.get("text")
        if text:
            lines=wrap_lines(text)
            self.paragraphs=["\n".join(lines[i:i+6]) for i in range(0,len(lines),6)]
        self.notice="" if self.length() else "Ничего не найдено"
        self.dirty=True

    def launch(self,job):
        from urllib.parse import urlsplit
        kind = job["action"]
        try:
            domain = urlsplit(job.get("media") or job.get("url") or "").hostname or kind
        except ValueError:
            self.notice="Некорректный адрес"
            return
        if kind in ("wiki","article","discover") or (kind=="search" and not (
                os.environ.get("BADDLE_GOOGLE_CX") and os.environ.get("BADDLE_GOOGLE_KEY"))):
            domain = "wikipedia"
        if domain in self.limits and time.monotonic() < self.limits[domain]:
            self.notice=f"Пауза источника · {int(self.limits[domain]-time.monotonic())+1} с"
            return
        if self.future:
            self.notice="Ещё идёт предыдущий запрос"
            return
        if job["action"]=="voice":
            self.future=self.executor.submit(speak,job["text"])
            self.notice="Озвучка…"
        elif not self.online:
            self.notice="Сеть отключена"
            return
        elif time.monotonic()<self.ready:
            self.notice="Секунду…"
            return
        else:
            self.ready=time.monotonic()+1.5
            self.future=self.executor.submit(request,job)
            self.notice="Загрузка…"
            self.request_count+=1
            if self.feed:
                self.feed_requests+=1
        self.provider = domain
        self.job_id=self.epoch

    def receive(self):
        if not self.future or not self.future.done():
            return
        current,self.future=self.future,None
        try:
            response=current.result()
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,ImportError):
            response=dict(error="Источник недоступен")
        self.dirty=True
        if "retry" in response:
            self.limits[self.provider]=time.monotonic()+min(604800,response["retry"])
        if self.job_id!=self.epoch:
            self.notice=""
            return
        if self.feed and not response.get("error") and "speech" not in response:
            self.feed_received+=1
        if response.get("error"):
            self.notice=response["error"]
        elif "speech" in response:
            self.audio=response["speech"]
            self.voices+=1
            self.notice="Чтение вслух"
        elif "movie" in response:
            self.received+=1
            self.last_source=self.provider
            self.play(response["movie"],response["item"])
        else:
            self.received+=1
            self.last_source=self.provider
            self.select(response)
            self.feed_speak=self.feed and bool(self.paragraphs)

    def broadcast(self):
        # The programme is a property of the terminal. It does not inspect the
        # agent's position, memory, prior clicks or rewards to select a subject.
        if self.future or self.playing or self.audio:
            return
        if self.feed_speak and self.paragraphs:
            self.feed_speak=False
            self.launch(dict(action="voice",text=self.paragraphs[self.index]))
            self.dirty=True
            return
        if self.feed_wait:
            self.feed_wait-=1
            return
        if self.feed_turn%2:
            films=solar_movies()
            self.launch(films[(self.feed_turn//2)%len(films)])
        else:
            self.launch(dict(action="discover",lang="ru"))
        self.feed_turn+=1
        self.feed_wait=300
        self.dirty=True

    def play(self,frames,item):
        self.screenings+=1
        self.select(dict(source=item["brief"],title=item["title"],url=item.get("url",""),
                         rights=item.get("rights","")))
        self.notice=""
        self.movie=frames
        self.playing=True

    def open_selected(self):
        if self.movie:
            if self.index==len(self.movie)-1:
                self.index=0
            self.playing=not self.playing
        elif self.paragraphs:
            self.index=min(len(self.paragraphs)-1,self.index+1)
        elif self.length():
            item=self.page["items"][self.index]
            if item["action"]=="book":
                self.select(item)
            elif item["action"]=="local":
                frames=[]
                for i in range(600):
                    path=item["directory"]/f"{i:03}.jpg"
                    if not path.is_file():
                        break
                    with Image.open(path) as image:
                        frames.append(pack_jpg(image.convert("RGB").resize((416,234))))
                if frames:
                    self.play(frames,item)
            else:
                self.launch(item)

    def press(self,key):
        if type(key) is not int or not 0 <= key < 75:
            raise ValueError("Unknown terminal key")
        self.key_presses+=1
        if self.feed or key==74:
            self.epoch+=1
            self.feed=key==74 and self.online and not self.feed
            self.feed_speak=False
            self.feed_wait=0
            self.audio=b""
            self.reset_audio=True
            self.dirty=True
            self.notice="" if self.online else "Сеть отключена"
            if key==74:
                self.playing=False
                return
        # Rows of the touchscreen. A finger reports its cell, never the title or a target URL.
        if 66<=key<70:
            if self.movie:
                key=9
            elif self.paragraphs:
                key=6 if key<68 else 7
            else:
                target=self.index//4*4+key-66
                if target>=self.length():
                    return
                self.index=target
                key=9
        if key==72:
            key=10
        self.dirty = True
        self.notice=""
        if key in (1,2,3,4,5,8,9,10,65,70,71,73) and not (self.future and key in (2,4,10,65,70)):
            self.epoch+=1
        if key in (1,2,3,4,5,6,7,8,9,10,65,70,71,73):
            self.audio=b""
            self.reset_audio=True
        if key==70:
            self.launch(dict(action="discover",lang="en" if self.english else "ru"))
        elif key==71:
            self.select(dict(source="Видео",items=self.reels+(solar_movies() if self.online else [])))
            if self.reels:
                self.open_selected()
        elif key==73:
            self.select(dict(source="Библиотека",items=self.books))
        elif key==0:
            self.english=not self.english
        elif key==1:
            found=[item for item in self.books if self.query.lower() in (item["title"]+" "+item["text"]).lower()]
            self.select(dict(source="Книги",items=found))
        elif key in (2,3,4,65):
            term=self.query.strip()
            if key==3 and not term:
                self.select(dict(source="Видео",items=self.reels+(solar_movies() if self.online else [])))
            elif key==3 and len(term)==8 and term.isdecimal() and self.online:
                try:
                    self.select(dict(source="NASA / SDO",items=solar_movies(term)))
                except ReaderError as exc:
                    self.notice=str(exc)
            elif not term and key in (2,65):
                self.launch(dict(action="discover",lang="en" if self.english else "ru"))
            elif not term:
                self.notice="Введите запрос"
            elif key==4:
                url=term if term.startswith("https://") else "https://"+term
                self.launch(dict(action="read",url=url))
            elif key==65:
                self.launch(dict(action="wiki",query=term,lang="en" if self.english else "ru"))
            else:
                self.launch(dict(action="clips" if key==3 else "search",query=term))
        elif key==5 and self.stack:
            old,pos=self.stack.pop()
            self.select(old,False)
            self.index=min(max(0,self.length()-1),pos)
        elif key in (6,7):
            amount=30 if self.movie else 1
            self.index=max(0,min(self.index+(-amount if key==6 else amount),self.length()-1))
        elif key==8:
            if self.paragraphs and self.page.get("items"):
                self.select(dict(source="Ссылки",items=self.page["items"]))
            elif self.page.get("url"):
                self.select(dict(title=self.page["title"],source="Источник",
                                 text=self.source+" "+self.page["url"]+" "+self.page.get("rights","")))
            else:
                self.notice="Нет ссылок"
        elif key==9:
            self.open_selected()
        elif key==10 and self.length() and not self.movie:
            text=self.paragraphs[self.index] if self.paragraphs else self.page["items"][self.index]["title"]
            self.launch(dict(action="voice",text=text))
        elif 11<=key<=62:
            alpha=EN.lower() if self.english else RU
            self.query=(self.query+(alpha+SIGNS)[key-11])[:64]
        elif key==63:
            self.query=self.query[:-1]
        elif key==64:
            self.query=""

    def render(self):
        image=Image.new("RGB",(768,432),"#0d2534")
        draw=ImageDraw.Draw(image)

        def label(x,y,value,width,size=28,color="#eff8fb",bold=False):
            font=face(size,bold)
            line=" ".join(str(value).split())[:96]
            while line and draw.textlength(line,font=font)>width:
                line=line[:-1]
            draw.text((x,y),line,fill=color,font=font)

        aqua="#85ebd0"
        amber="#ffd290"
        label(22,7,self.source,580,26,aqua,True)
        label(630,7,"ЭФИР" if self.feed else ("EN" if self.english else "РУ")+("  NET" if self.online else "  LOC"),130,23,amber,True)
        if self.movie:
            with Image.open(BytesIO(self.movie[self.index])) as src:
                image.paste(src.resize((592,333)),(88,47))
            label(20,387,self.notice or self.page["title"],560,22)
            if self.page.get("rights") and self.source=="NASA / SDO":
                label(87,368,self.page["rights"],595,15,aqua)
        else:
            draw.rounded_rectangle((16,52,750,111),12,fill="#193e51")
            label(34,56,"› "+self.query[-30:]+"|",690,32,amber,True)
            if self.paragraphs:
                label(23,119,self.page["title"],720,29,amber,True)
                for i,line in enumerate(self.paragraphs[self.index].splitlines()):
                    label(24,161+35*i,line,720,29)
            elif self.length():
                base=self.index//4*4
                for i,item in enumerate(self.page["items"][base:base+4]):
                    selected=base+i==self.index
                    y=124+64*i
                    if selected:
                        draw.rounded_rectangle((16,y,750,y+60),9,fill="#286863")
                    label(32,y-1,item["title"],681,26,amber if selected else "#edf7fe",True)
                    label(32,y+30,item["brief"],681,20,"#b8d5e8")
            label(22,388,self.notice or ("OK   открыть     ·     ↑  ↓   листать" if self.length() else "Пусто"),
                  590,23,aqua)
        label(630,389,f"{self.index+1 if self.length() else 0} / {self.length()}",129,20,amber)
        return pack_jpg(image)

    def tick(self, keys=()):
        self.receive()
        for k in keys:
            self.press(k)
        if self.feed:
            self.broadcast()
        packet={}
        if self.dirty or self.playing:
            packet.update(image=base64.b64encode(self.render()).decode("ascii"),en=self.english)
            self.dirty=False
        if self.reset_audio:
            packet["mute"]=True
            self.reset_audio=False
        if self.audio:
            packet["audio"]=base64.b64encode(self.audio[:4410]).decode("ascii")
            self.audio=self.audio[4410:]
            if not self.audio:
                self.notice=""
                self.dirty=True
        if self.playing:
            if self.index+1 < len(self.movie):
                self.index+=1
            else:
                self.playing=False
        return packet
