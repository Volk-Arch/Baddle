"""Offline viewer for an already completed, matched two-table study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.table_observer import hands_below_frame, measure, revisit


def internal(rows):
    """Measure valid optical comparisons separately from their magnitude."""
    free = [r for r in rows if r["phase"] == "free"]
    pairs = [r["comparison"] for r in free if r["comparison"] is not None]
    power = sum(p["observed"] for p in pairs)
    return dict(frames=len(free), below=sum(hands_below_frame(r["sensors"], r.get("fov_deg", 90.)) for r in free),
                motion=sum(r["eye_motion"] for r in free),
                aligned=sum(r["overlap"] is not None for r in free),
                effect=sum(p["error"] for p in pairs)/power - 1 if power else None)


def alternate(rows, frames, geometry, side):
    """Same opposite location at fixed final placement, whatever the history.

    Reconstruct the independent observer from REWIND. Check the live angular
    measurement on every frame before measuring the alternative location.
    """
    location = geometry["a" if side == "b" else "b"]
    result = []
    for row, frame in zip(rows, frames, strict=True):
        t = frame["telemetry"]
        body = t["body"]
        state = dict(pose=t["pose"], yaw=t["yaw"], head=[1.32*body["tilt"], -1.4*body["pan"], 0.],
                     fov_deg=row.get("fov_deg", t.get("fov_deg", 90.)))
        comparison = measure(state, t["gaze"], t["ball"], location, radius=geometry["radius"])
        angle, live = comparison["ball_deg"], row["observation"]["ball_deg"]
        if (angle is None) != (live is None) or (live is not None and abs(angle-live) > 1.e-4):
            raise ValueError("REWIND and the live observation disagree")
        result.append(dict(seconds=row["seconds"], observation=comparison))
    return result


def contrast(unchanged, displaced):
    """Real part of <held, familiar - displaced> per node before new action."""
    a, b = unchanged[0], displaced[0]
    if a["gaze"] != b["gaze"] or abs(a["seconds"] - b["seconds"]) > 1.e-8:
        return None
    x, y = ((row.get("goal") or {}).get("1") for row in (a, b))
    if not x or not y or abs(x["span"] - y["span"]) > 1.e-8:
        return None
    return x["shift"] - y["shift"]


def zero_report(study):
    def trial(name, title):
        row = study[name]
        free = row["free"]
        seen = f'{int(free["ball_fovea_frames"])} / {int(free["gaze_frames"])}'
        gap = f'{100 * float(free["min_pinch_m"]):.1f}'.replace(".", ",")
        back = "—" if name[0] == name[2] else ("да" if row.get("look_back_s") is not None else "нет")
        return f"""<article><h2>{title}</h2>
        <p>Шар в фовее <b>{seen}</b> кадров</p>
        <p>Возврат взгляда к прежнему месту <b>{back}</b></p>
        <p>Минимальное расстояние <b>{gap} см</b></p>
        <p>Захват <b>{'да' if row['grasped'] else 'нет'}</b></p>
        <a href="{name}.html">Смотреть REWIND ↗</a></article>"""

    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Baddle-Zero · Два стола</title>
    <style>body{{font:16px/1.5 system-ui;max-width:900px;margin:4vh auto;padding:0 16px;color:#172e36}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:1em}}
    article{{background:#eff5f4;padding:1.3em;border-radius:14px}}h2{{font-size:1.2em;margin-top:0}}
    b{{float:right}}a{{color:#046b69}}p{{overflow:auto}}</style>
    <h1>Два стола и шар</h1><p>Baddle-Zero · Свободное движение после знакомства</p>
    <main>{trial("a-b","Слева → справа")}{trial("b-a","Справа → слева")}
    {trial("a-a","Остался слева")}{trial("b-b","Остался справа")}</main>
    <p>Расстояние измерено от ближайшей точки захвата до центра шара. Фовеа определяется
    по проекции шара без проверки перекрытий. Соседние кадры могут относиться к одной фиксации.</p>
    <a href="report.json">Данные четырёх проб</a></html>"""


def compose(folder):
    def read(filename):
        return json.loads((folder / filename).read_text(encoding="utf-8"))

    study = read("report.json")
    if set(study) == {"a-a", "a-b", "b-a", "b-b"}:
        return zero_report(study)
    geometry = read("initial.json")["tables"]
    trials = study["results"]
    if not study["complete"]:
        raise ValueError("Incomplete study")
    for side in ("a", "b"):
        for key in ("prefix_sha256", "live_sha256"):
            if trials[side+"-a"][key] != trials[side+"-b"][key]:
                raise ValueError("Unmatched branches")

    def when(t):
        return "—" if t is None else f"{t:.2f} с".replace(".", ",")

    def agreement(side, other):
        value = contrast(read(f"{side}-{side}.json"), read(f"{side}-{other}.json"))
        return "—" if value is None else f"{value:+.6f}".replace(".", ",")

    def card(name):
        rows, result = read(name+".json"), trials[name]
        moved = name[0] != name[2]
        player = (folder/(name+".html")).read_text(encoding="utf-8")
        record = json.loads(player.split('id="rw-record">', 1)[1].split('</script>', 1)[0])
        track = alternate(rows, record["frames"][result["prefix_frames"]:], geometry, name[2])
        first, back = revisit(track)
        eligible = sum(r["observation"]["origin_in_view"] for r in track)
        hits = sum(bool(r["observation"]["origin_fovea"]) for r in track)
        prior, free = result["exposure"], result["free"]
        title = name.upper().replace("-", " → ")
        events = (f"На шаре <b>{when(first)}</b> · " +
                  ("возврат к прежнему месту" if moved else "переход к пустому месту") + f" <b>{when(back)}</b>")
        status = ("Переложил" if result["placed"] else "Был захват" if result["grasped"]
                  else "Без захвата")
        dots = []
        for row in track:
            obs = row["observation"]
            time = row["seconds"]
            for key, color, y, label in (("ball", "#ae3420", 8, "Шар"),
                                         ("origin", "#00685f", 23, "Второй стол")):
                if obs[key+"_fovea"]:
                    dots.append(f'<circle cx="{4+392*time/result["seconds"]:.2f}" cy="{y}" '
                                f'r="3.4" fill="{color}"><title>{label} · {when(time)}</title></circle>')
        inside = notes = ""
        if (folder / (name+"-inside.html")).is_file():
            inside = f'<a href="{name}-inside.html">Изнутри ↗</a>'
            sample = internal(read(name+"-inside.json"))
            effect = sample["effect"]
            error = "—" if effect is None else f"{100*effect:+.1f}%".replace(".", ",")
            notes = f"""<p>Обе кисти ниже кадра · {sample['below']}/{sample['frames']}<br>
            Ток сетчатки измерен · {sample['motion']}/{sample['frames']}<br>
            Сопоставление тока с прогнозом · {sample['aligned']}/{sample['frames']}<br>
            Изменение квадратичной ошибки с прогнозом MM · {error}</p>"""
        return f"""<article><header><h2>{title}</h2>{inside}<a href="{name}.html">Открыть REWIND ↗</a></header>
        <div class="pair"><img src="{name}-exposure.jpg" alt="Левый глаз до вмешательства">
        <img src="{name}-free.jpg" alt="Левый глаз после вмешательства"></div>
        <div class="line"><span>Знакомство · {prior['ball_fovea_frames']}/{prior['frames']} кадров</span>
        <span>Свобода · {free['ball_fovea_frames']}/{free['frames']} кадров</span></div>
        <p>{events}</p><div class="line">Точка на втором столе в фовее в {hits} из {eligible} кадров, где виден её центр</div>
        <svg viewBox="0 0 400 31" role="img" aria-label="Попадания в фовею после освобождения приводов">
        <path d="M4 8h392 M4 23h392" stroke="#ddd" fill="none"/>{''.join(dots)}</svg>
        <div class="line"><span>0 с</span><span>{when(result['seconds'])}</span></div>
        <p>{status} · до центра шара минимум <b>{100*free['min_pinch_m']:.1f} см</b></p>
        {notes}
        <details><summary>Проекция ожидания V1 до и после</summary>
        <div class="pair"><img src="{name}-exposure.v1.jpg" alt="Ожидание до">
        <img src="{name}-free.v1.jpg" alt="Ожидание после"></div>
        <p>Остаток ожидания восстановлен через зрительную память. Яркость изображения сама по себе
        не показывает, как сильно Baddle хочет что-то сделать.</p></details></article>"""

    count = sum(t["placed"] and any(e["source"] == t["released_on"] and e["target"] == t["familiar"]
                                    for e in t.get("transfers", ()))
                for t in (trials["a-b"], trials["b-a"]))
    mode = ""
    if "open_motor" in study:
        if study["open_motor"]:
            mode = ('<b>Контроль</b> · После знакомства прервана передача остатка ожидания к приводам. '
                    '<a href="../index.html">С подключённым ожиданием →</a>')
        else:
            mode = "<b>Ожидание подключено к приводам</b>"
            if (folder / "open" / "report.json").is_file():
                mode += ' · <a href="open/index.html">Контроль с разомкнутой связью →</a>'
        if study.get("practice_frames"):
            mode += f'<br>До знакомства в парке подано {study["practice_frames"]} пробных воздействий.'
        mode = f"<p>{mode}</p>"
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Baddle · Два стола и шар</title><style>
    body{{margin:3vw auto;padding:0 3vw;max-width:1120px;background:#f5f2eb;color:#272522;font:16px/1.5 system-ui}}
    main,.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.pair{{gap:3px}}
    article{{background:white;padding:20px;border-radius:12px;min-width:0}}
    header,.line{{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}}
    h1,h2{{line-height:1.15;margin:0 0 12px}}h1{{font-size:clamp(27px,4vw,44px)}}
    .line,details,footer{{font-size:14px;color:#57544f}}.line{{margin-top:4px}}
    img,svg{{width:100%;display:block}}summary{{cursor:pointer}}a,summary{{color:#00685f}}
    footer{{margin-top:20px}}@media(max-width:780px){{main{{grid-template-columns:1fr}}}}
    </style><h1>Два стола и шар</h1>{mode}<p>Полный перенос с возвратом на прежний стол в <b>{count} из 2</b> перестановок.
    В каждой паре проверено совпадение ощущений, взгляда, команд и полей перед вмешательством.</p>
    <p>На снимках слева последний кадр знакомства, справа первый кадр после освобождения приводов.
    Точки показывают, когда в область фовеи попадали <b style="color:#ae3420">● шар</b> или
    <b style="color:#00685f">● точка на втором столе</b>. В верхнем ряду там раньше лежал шар.
    В нижнем ряду она всегда была пустой. Внутри каждого столбца положение шара после вмешательства совпадает.</p>
    <main>{''.join(card(k) for k in ('a-b', 'b-a', 'b-b', 'a-a'))}</main>
    <h2 style="margin-top:24px">Что совпало с ожиданием</h2>
    <p>После знакомства с A <b>{agreement("a","b")}</b> · после знакомства с B <b>{agreement("b","a")}</b></p>
    <p>Сравниваем проекции двух первых сенсорных откликов на одно и то же предыдущее ожидание.
    Плюс означает большее совпадение для привычного положения, минус для перестановки.
    Это разность на один узел кристалла по всем ощущениям. Она не измеряет намерение.</p>
    <footer>Время отсчитывается от освобождения приводов. Прочерк означает отсутствие наблюдения.
    Взгляд обратно учитывается только после отдельного попадания нового положения шара в фовею.
    Измеряется геометрия проекции, возможные перекрытия не проверяются. Расстояние измерено от ближайшей точки
    захвата до центра шара. Успех требует захвата, удержания над обоими столами, отпускания и устойчивого положения на исходном столе
    в течение последней секунды. <a href="report.json">Данные опыта</a></footer></html>"""


def publish(folder):
    (folder / "index.html").write_text(compose(folder), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    publish(parser.parse_args().folder)
