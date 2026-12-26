"""Read-only Internet worker for the world terminal. Run with python -I, one bounded request per job."""
from __future__ import annotations

import html
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from http.client import HTTPSConnection, HTTPException
import ipaddress
import json
import os
import re
import socket
import ssl
import sys
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit


AGENT = "BaddleWorld/1.1 (educational 3D reading terminal; read-only)"
CHARS = re.compile(r"[а-яёА-ЯЁa-zA-Z0-9 .,+()/\-]{1,64}")
DOMAIN = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}")
WIKI = {"ru":"ru.wikipedia.org","en":"en.wikipedia.org"}
BLOCKED = {"local","lan","internal","localhost","home","invalid","onion","test","corp","arpa"}
HTML_LIMIT = 1024*1024
VIDEO_LIMIT = 12*1024*1024
SOLAR_CREDIT = "Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams."
SOLAR_ROOT = "https://sdo.gsfc.nasa.gov/assets/img/dailymov/"


class ReaderError(ValueError):
    pass


class SlowDown(ReaderError):
    def __init__(self, header):
        self.seconds=60
        if header:
            try:
                if header.isdecimal():
                    self.seconds=max(1,int(header))
                else:
                    self.seconds=max(1,int((parsedate_to_datetime(header)-datetime.now(timezone.utc)).total_seconds())+1)
            except (TypeError,ValueError,OverflowError):
                self.seconds=60
        super().__init__(f"Пауза источника · {self.seconds} с")


def address(url):
    if (not isinstance(url, str) or len(url)>2048 or "\\" in url
            or any(ord(c)<32 or ord(c)==127 for c in url)):
        raise ReaderError("Некорректный адрес")
    parsed = urlsplit(url)
    if (parsed.scheme.lower()!="https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None,443)):
        raise ReaderError("Только публичные страницы HTTPS")
    host = parsed.hostname.encode("idna").decode("ascii").lower()
    if not DOMAIN.fullmatch(host) or host.split(".")[-1] in BLOCKED:
        raise ReaderError("Недоступное имя сайта")
    path = quote(parsed.path or "/", safe="/~:%@-._!$&'()*+,;=")
    qs = quote(parsed.query, safe="/~:%@-._!$&'()*+,;=?")
    return host, urlunsplit(("","",path,qs,""))


def resolve(host):
    # Do not look up an untrusted hostname a second time when opening the connection.
    replies = socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(reply[4][0]) for reply in replies]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback
                      or ip.is_link_local or ip.is_unspecified
                      or (ip.version==6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or
                                             ip in ipaddress.ip_network("64:ff9b::/96"))) for ip in ips):
        raise ReaderError("Закрытая сеть недоступна")
    return str(min(ips,key=lambda ip:ip.version))


class PublicConnection(HTTPSConnection):
    def connect(self):
        dest = resolve(self.host)
        raw = socket.create_connection((dest,443), timeout=self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw,server_hostname=self.host)
            if ipaddress.ip_address(self.sock.getpeername()[0]) != ipaddress.ip_address(dest):
                self.sock.close()
                raise ReaderError("Неожиданный адрес узла")
        except BaseException:
            raw.close()
            raise


def fetch(url, limit=HTML_LIMIT, *, domains=None, accept="text/html, text/plain"):
    for _ in range(4):
        host, path = address(url)
        if domains and host not in domains:
            raise ReaderError("Неожиданный адрес источника")
        link = PublicConnection(host,timeout=6,context=ssl.create_default_context())
        try:
            link.request("GET",path,headers={"User-Agent":AGENT, "Accept":accept,
                                             "Accept-Encoding":"identity","Connection":"close"})
            with link.getresponse() as r:
                if r.status in (301,302,303,307,308):
                    if domains and host=="www.googleapis.com":
                        raise ReaderError("Поиск не перенаправляется")
                    url = urljoin(url,r.getheader("Location",""))
                    continue
                if r.status==429 or (r.status==503 and r.getheader("Retry-After")):
                    raise SlowDown(r.getheader("Retry-After"))
                if r.status != 200:
                    raise ReaderError("Источник вернул HTTP "+str(r.status))
                if r.length is not None and r.length>limit:
                    raise ReaderError("Материал слишком велик")
                payload = r.read(limit+1)
                if len(payload)>limit:
                    raise ReaderError("Превышен объём загрузки")
                return url,r.headers.get_content_type(),r.headers.get_content_charset(),payload
        finally:
            link.close()
    raise ReaderError("Слишком много перенаправлений")


def api(host, path, params):
    _, mime, _, raw = fetch("https://"+host+path+"?"+urlencode(params),
                            domains={host},accept="application/json")
    if mime!="application/json":
        raise ReaderError("Нет ответа API")
    data = json.loads(raw)
    if "error" in data:
        raise ReaderError("Источник занят · "+plain(data["error"].get("code","API"),44))
    return data


def plain(text, limit=180):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(text))).split())[:limit]


def phrase(value):
    if not isinstance(value,str) or not CHARS.fullmatch(value) or not value.strip():
        raise ReaderError("Введите слово")
    return value.strip()


def wiki(query, lang):
    host = WIKI[lang]
    phrase(query)
    params = dict(action="query",format="json",formatversion=2,prop="extracts",
                  exintro=1,explaintext=1,exchars=220,exlimit=6)
    try:
        data = api(host,"/w/api.php",dict(params,generator="search",gsrsearch=query,gsrlimit=6))
        pages = sorted(data.get("query",{}).get("pages",[]),key=lambda p:p["index"])
    except ReaderError as error:
        if "busy" not in str(error):
            raise
        # A title lookup uses the article store without requiring a search index.
        data = api(host,"/w/api.php",dict(params,titles=query.lower(),redirects=1))
        pages = [p for p in data["query"]["pages"] if "pageid" in p]
    return dict(items=[dict(title=p["title"],brief=plain(p.get("extract","")),
                            action="article",lang=lang,page=p["pageid"],
                            url=f"https://{host}/?curid={p['pageid']}") for p in pages],source=host)


def article(page, lang):
    host = WIKI[lang]
    params = dict(generator="random",grnnamespace=0,grnlimit=1,grnfilterredir="nonredirects") if page is None else dict(pageids=int(page))
    data = api(host,"/w/api.php",dict(action="query",format="json",formatversion=2,
        prop="extracts|links|extlinks",explaintext=1,pllimit=18,plnamespace=0,ellimit=18,**params))
    p = data["query"]["pages"][0]
    refs = []
    for link in p.get("extlinks",[]):
        url = link["url"]
        try:
            domain,_ = address(url)
        except ValueError:
            continue
        refs.append(dict(title=domain,brief=url,action="read",url=url))
    for link in p.get("links",[]):
        label = link["title"]
        refs.append(dict(title=label,brief=host,action="wiki",query=label[:64],lang=lang))
    return dict(title=p["title"],text=plain(p.get("extract",""),18000),items=refs,
                url=f"https://{host}/?curid={int(p['pageid'])}", source=host+" · CC BY-SA")


def google(query):
    # Only this fixed API receives optional credentials explicitly set by the owner.
    key = os.environ.get("BADDLE_GOOGLE_KEY")
    cx = os.environ.get("BADDLE_GOOGLE_CX")
    if not (cx and key):
        return wiki(query, "ru" if re.search("[а-яё]",query.lower()) else "en")
    data = api("www.googleapis.com","/customsearch/v1",dict(key=key,cx=cx,q=phrase(query),safe="active",num=8))
    items = []
    for row in data.get("items",[]):
        try:
            address(row["link"])
        except ValueError:
            continue
        items.append(dict(title=plain(row["title"]),brief=plain(row.get("snippet","")),
                          action="read",url=row["link"]))
    return dict(items=items,source="Google")


class TextPage(HTMLParser):
    """Extract labels, prose and explicit links. No JS, forms, images, embeds or automatic requests."""
    SKIP = {"script","style","noscript","footer","nav","iframe","template","svg","form","video","audio","object"}
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.depth = 0
        self.title, self.content, self.refs = [],[],[]
        self.headline = False
        self.link, self.label = "",[]

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        if self.depth:
            return
        if tag=="title":
            self.headline=True
        if tag=="a":
            href = dict(attrs).get("href")
            self.link = urljoin(self.base,href) if href and not href.startswith("#") else ""
            self.label=[]

    def handle_data(self, data):
        if self.depth:
            return
        (self.title if self.headline else self.content).append(data)
        if self.link:
            self.label.append(data)

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.depth=max(0,self.depth-1)
        if tag=="title":
            self.headline=False
        if tag=="a" and self.link:
            url, self.link=self.link,""
            try:
                host,_=address(url)
            except ValueError:
                return
            label=plain(" ".join(self.label))
            if label and len(self.refs)<48:
                self.refs.append(dict(title=label,brief=host,url=url,action="read"))


def read(url):
    final, mime, encoding, payload = fetch(url)
    if mime not in {"text/html","text/plain","application/xhtml+xml"}:
        raise ReaderError("Нужна текстовая страница")
    text = payload.decode(encoding or "utf-8",errors="replace")
    page = TextPage(final)
    if mime == "text/plain":
        page.content.append(text)
    else:
        page.feed(text)
        page.close()
    host,_=address(final)
    return dict(title=plain(" ".join(page.title)) or host, source=host,
                text=plain(" ".join(page.content),18000),items=page.refs,url=final)


def fields(rows):
    return {r["name"]:r["value"] for r in rows if "name" in r and "value" in r}


def silent(meta, mime):
    if not meta or "audio" in meta:
        return False
    if mime=="video/webm":
        return meta.get("fileformat")=="webm" and bool(meta.get("video"))
    if mime=="video/ogg" and meta.get("streams"):
        return all(fields(stream["value"]).get("type")=="Theora" for stream in meta["streams"])
    return False


def clips(query):
    host="commons.wikimedia.org"
    data=api(host,"/w/api.php",dict(action="query",format="json",formatversion=2,
        generator="search",gsrsearch="filetype:video "+phrase(query),gsrnamespace=6,gsrlimit=20,
        prop="videoinfo",viprop="url|mime|size|metadata|extmetadata",
        viextmetadatafilter="LicenseShortName|Artist|LicenseUrl"))
    entries=[]
    for p in sorted(data.get("query",{}).get("pages",[]),key=lambda r:r["index"]):
        if not p.get("videoinfo"):
            continue
        v=p["videoinfo"][0]
        tags=v.get("extmetadata",{})
        license_name=plain(tags.get("LicenseShortName",{}).get("value",""))
        if not re.fullmatch(r"(Public domain|CC0|CC BY(-SA)? [1-4]\.0)",license_name):
            continue
        if (v["size"]>VIDEO_LIMIT or v["width"]>1920 or v["height"]>1080
                or "duration" not in v or not 0<v["duration"]<=180):
            continue
        if not silent(fields(v.get("metadata",[])),v["mime"]):
            continue
        if address(v["url"])[0]!="upload.wikimedia.org":
            continue
        artist=plain(tags.get("Artist",{}).get("value",""),120)
        entries.append(dict(action="clip",title=p["title"].removeprefix("File:"),
                            url=v["descriptionurl"],media=v["url"],duration=v["duration"],
                            brief=f"{license_name} · {artist}", rights=tags.get("LicenseUrl",{}).get("value","")))
    return dict(items=entries[:8],source=host)


def solar_movies(day=""):
    # A fresh, keyboard-accessible catalogue of daily SDO instrument movies.
    try:
        date = datetime.strptime(day,"%Y%m%d") if day else datetime.now(timezone.utc)-timedelta(days=2)
    except ValueError as exc:
        raise ReaderError("Дата в формате ГГГГММДД") from exc
    if date.year<2010 or date.date()>datetime.now(timezone.utc).date():
        raise ReaderError("Нет данных за выбранную дату")
    root=SOLAR_ROOT+date.strftime("%Y/%m/%d/")
    items=[]
    for channel in ("0193","0171","0211","0304","0131"):
        media=root+date.strftime("%Y%m%d")+f"_1024_{channel}.ogv"
        items.append(dict(action="solar",url=root,media=media,
                          title=f'Солнце · AIA {int(channel)} Å · {date:%d.%m.%Y}',brief="NASA / SDO",
                          rights=SOLAR_CREDIT))
    return items


def perform(job):
    action = job["action"]
    if action=="wiki":
        return wiki(job["query"],job["lang"])
    if action=="article":
        return article(job["page"],job["lang"])
    if action=="discover":
        return article(None,job["lang"])
    if action=="search":
        return google(job["query"])
    if action=="read":
        return read(job["url"])
    if action=="clips":
        return clips(job["query"])
    if action in ("clip","solar"):
        solar = action=="solar"
        if solar and not re.fullmatch(re.escape(SOLAR_ROOT)+r"\d{4}/\d{2}/\d{2}/\d{8}_1024_\d{4}\.ogv",job["media"]):
            raise ReaderError("Неизвестная лента")
        host = "sdo.gsfc.nasa.gov" if solar else "upload.wikimedia.org"
        _,mime,_,data=fetch(job["media"],VIDEO_LIMIT,domains={host},
                            accept="video/webm, video/ogg, application/ogg, application/octet-stream")
        allowed = {"video/webm","video/ogg","application/ogg","application/octet-stream"}
        if mime not in allowed or not data.startswith((b"OggS",b"\x1aE\xdf\xa3")):
            raise ReaderError("Видео недоступно")
        # Ephemeral material. Never pass a URL or playlist to a native decoder.
        with open("input.video","xb") as out:
            out.write(data)
        return dict(ready=True)
    raise ReaderError("Неизвестный запрос")


if __name__=="__main__":
    try:
        result=perform(json.loads(sys.stdin.buffer.read(12288)))
    except SlowDown as exc:
        result=dict(error=str(exc),retry=exc.seconds)
    except ReaderError as exc:
        result=dict(error=str(exc))
    except (OSError,HTTPException,ValueError,TypeError,LookupError,RecursionError,AttributeError):
        result=dict(error="Не удалось прочитать источник")
    print(json.dumps(result,ensure_ascii=True,allow_nan=False))
