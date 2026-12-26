"""Recover part movements from a user-selected single-camera file. Offline. No simulator or learner."""
from __future__ import annotations

import argparse
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from api.rewind_export import export_html
from world.assembly import evidence
from world.rewind import Rewind


def sheet():
    import cv2
    family=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cards=[]
    for code in range(1,17):
        cells=cv2.aruco.generateImageMarker(family,code,6)
        ink="".join(f'<rect x="{x+1}" y="{y+1}" width="1" height="1"/>' for y,x in zip(*np.where(cells==0)))
        cards.append(f'<section><svg viewBox="0 0 8 8" shape-rendering="crispEdges">{ink}</svg><b>{code:02}</b></section>')
    return """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>REWIND · Лист меток</title>
<style>@page{size:A4;margin:10mm}body{width:184mm;margin:8mm auto;color:#161616;font:11pt/1.35 system-ui}
h1{font-size:17pt;margin:0}p{margin:3mm 0}main{display:grid;grid-template-columns:repeat(4,46mm)}
section{box-sizing:border-box;height:47mm;display:flex;flex-direction:column;align-items:center;
border:0.2mm dashed #bbb}svg{display:block;width:40mm;height:40mm}b{font:10pt monospace}</style>
<h1>REWIND　 /　 16 меток для съёмки сверху</h1>
<p>Печатайте на белой матовой бумаге. Разрежьте по пунктиру, сохранив белые поля.
Используйте один номер на деталь или лоток. Камера должна оставаться неподвижной.</p>
<main>"""+"".join(cards)+"""</main>
<p>Снимите все метки в начале. После перемещения оставьте метку открытой на одну секунду.
Перетащите видео на Rewind.cmd. Изображения обрабатываются локально. Встроенная проверка использует Bench-camera.mp4.</p>
<p>ArUco 4×4 / 50　 ·　 Чёрное поле 30 мм при печати в масштабе 100 %</p></html>"""


def video_frames(path,start,fps,seconds):
    source=path.resolve(strict=True)
    formats={".mp4":"mov",".mov":"mov",".m4v":"mov",".mkv":"matroska",".webm":"matroska",".avi":"avi"}
    if not source.is_file() or source.suffix.lower() not in formats:
        raise ValueError("Нужен MP4, MOV, M4V, MKV, WebM или AVI")
    exe=shutil.which("ffmpeg")
    if not exe:
        raise ValueError("В PATH отсутствует FFmpeg")
    size=800*450*3
    args=[exe,"-loglevel","error","-nostdin","-threads","2","-protocol_whitelist","file",
          "-ss",str(start),"-f",formats[source.suffix.lower()],"-i",str(source),"-an","-sn","-dn",
          "-map","0:v:0","-vf",f"fps={fps},scale=800:450:force_original_aspect_ratio=decrease,pad=800:450:(ow-iw)/2:(oh-ih)/2",
          "-frames:v",str(fps*seconds),"-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    with subprocess.Popen(args,stdout=subprocess.PIPE,stdin=subprocess.DEVNULL) as process:
        try:
            while True:
                pixels=process.stdout.read(size)
                if not pixels:
                    break
                if len(pixels)!=size:
                    raise ValueError("Неполный кадр")
                with BytesIO() as buf:
                    Image.frombytes("RGB",(800,450),pixels).save(buf,"JPEG",quality=88)
                    yield buf.getvalue()
            if process.wait():
                raise ValueError("Не удалось прочитать видеозапись")
        finally:
            if process.poll() is None:
                process.terminate()


def observe(source,dest,start=0,fps=8,seconds=180):
    if not (1<=fps<=15 and seconds>=1 and 3<=fps*seconds<=2400 and start>=0):
        raise ValueError("Выберите 1–15 кадров/с и от 3 до 2400 кадров за один просмотр")
    log=Rewind(capacity=fps*seconds)
    for seq,jpg in enumerate(video_frames(source,start,fps,seconds),start*fps+1):
        # Duplicate the byte reference for Rewind's existing two-channel grid.
        # Only the top image and its change mask are written to the result.
        log.push(seq,(jpg,jpg),{"region":"bench"})
    frames=log.snapshot()
    if not frames:
        raise ValueError("Нет кадров в выбранном интервале")
    result=evidence(frames)
    moves=result["moves"]
    dest.mkdir(parents=True,exist_ok=False)
    note=(f"Одна неподвижная камера · с {start} с · {len(frames)} кадров · {fps} кадров/с · "
          f"меток с исходной позицией {len(result['starts'])} · смещений {len(moves)}. "
          "Восстановлены видимые позиции. Обратный порядок не учитывает крепления и соединения.")
    if len(frames)==fps*seconds:
        note+=" Достигнут конец выбранного интервала."
    with (dest/"REWIND.html").open("xb") as f:
        f.writelines(export_html(frames,caption=note,single=True,dt=1/fps))
    (dest/"evidence.json").write_text(json.dumps(dict(result,fps=fps,start=start,frames=len(frames)),
                                               ensure_ascii=False,indent=1),encoding="utf8")
    print(note)
    print(" ".join(str(m["code"]) for m in moves))
    print(dest.resolve()/"REWIND.html")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",nargs="?",type=Path)
    cli.add_argument("--labels",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--fps",type=int,default=8)
    cli.add_argument("--seconds",type=int,default=180)
    opt=cli.parse_args()
    if opt.labels:
        with opt.labels.open("x",encoding="utf8") as f:
            f.write(sheet())
    elif opt.source:
        target=opt.out or ROOT/"data"/"rewind"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        try:
            observe(opt.source,target,opt.start,opt.fps,opt.seconds)
        except (ValueError,OSError,subprocess.SubprocessError) as error:
            cli.error(str(error))
    else:
        cli.error("Provide a source video or --labels PATH")
