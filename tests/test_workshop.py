"""Public terminal boundaries, observer-only assembly and live Godot fixtures."""
from __future__ import annotations

from concurrent.futures import Future
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from api.rewind_export import export_html
from world import web_reader as reader
from world.assembly import reconstruct, TagCamera
from world.rewind import Rewind
from world.room_link import Room, SENSES
from world.terminal import Terminal, key_contacts, wrap_lines, EN, SIGNS, RU


def sticker(code=3):
    import cv2
    paper=np.full((450,800),255,dtype=np.uint8)
    if code is not None:
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        paper[60:116,80:136]=cv2.aruco.generateImageMarker(dictionary,code,56)
    buf=io.BytesIO()
    Image.fromarray(paper).save(buf,'JPEG')
    return buf.getvalue()


class WorkshopTests(TestCase):
    def test_repeated_pressure_cannot_create_a_motor_trace_without_motion(self):
        from house.runtime import Runtime
        from world.room import RoomBody
        from world.room_link import PORTS, DriveHistory, Observation, SHAPE
        rt = Runtime(auto_load=False, n=512, k=16)
        body = RoomBody(rt, dual=False)
        skin = np.zeros((6, len(SENSES)))
        skin[:, -2] = .9
        skin[0, -2] = 0.
        h = DriveHistory(np.zeros((6, len(PORTS))), skin, 6)
        image = np.zeros(SHAPE, np.uint8)
        obs = Observation(image, image, dict(zip(SENSES, skin[-1])), np.zeros(2205))
        with patch.object(rt, "see", return_value={"paired": True, "mismatch": rt.core.mismatch,
                                                   "response": rt.core.motor_wave, "pcm": obs.pcm}):
            for _ in range(4):
                body.respond(obs, h)
                skin[0, -2] = .9
        self.assertEqual(body.touches, 1)
        self.assertFalse(bool(rt.core.W_tot.any()))

    def test_one_camera_archive_contains_no_robot_or_duplicate_jpeg(self):
        from scripts.rewind_video import sheet
        self.assertEqual(sheet().count("<svg"),16)
        log=Rewind()
        for i in range(3):
            log.push(i+1,(sticker(1),sticker(2)),{"region":"bench","pose":[11,1,1]})
        archive=b"".join(export_html(log.snapshot(),single=True,dt=.125))
        meta=json.loads(archive.split(b'id="rw-record">')[1].split(b"</script>")[0])
        self.assertTrue(meta["single"])
        self.assertEqual(meta["dt"],.125)
        self.assertIsNone(meta["frames"][0]["telemetry"])
        self.assertIsNone(meta["frames"][0]["views"][0])
        self.assertEqual(list(meta["service"]["starts"]),["2"])

    def test_marker_and_empty_photo(self):
        cam=TagCamera()
        self.assertEqual(cam.locate(sticker()),{3:(107.5,87.5)})
        self.assertEqual(cam.locate(sticker(None)),{})

    def test_unobserved_and_unsettled_locations_not_inferred(self):
        markers=[{2:(42,19)}]*3+[{},{}]+[{2:(200,31)},{2:(100,72)}]+[{2:(300,100)}]*2
        incomplete=reconstruct(enumerate(markers,1))
        self.assertFalse(incomplete["moves"])
        result=reconstruct([*enumerate(markers,1),(10,{2:(301,101)}),
                            (31,{2:(42,18)}),(32,{2:(42,18)}),(33,{2:(42,18)})])
        self.assertEqual([e["missing"] for e in result["moves"]],[2,20])
        self.assertEqual([e["after"] for e in result["moves"]],[8,31])
        self.assertEqual(result["moves"][0]["origin"],(42.,19.))
        self.assertEqual(result["moves"][1]["target"],(42.,18.))

    def test_tag_channel_requires_stationary_bench_view_and_escapes_caption(self):
        log=Rewind()
        empty=sticker(None)
        top=sticker()
        for n in range(1,6):
            log.push(n,(empty,top),{"region":"home" if n==1 else "bench"})
        self.assertIsNone(log.exposure(1).markers)
        self.assertEqual(log.exposure(2).markers[3],(107.5,87.5))
        html=b"".join(export_html(log.snapshot(),caption="</script><x>"))
        archive=json.loads(html.split(b'id="rw-record">')[1].split(b"</script>")[0])
        self.assertEqual(archive["caption"],"</script><x>")
        self.assertEqual(archive["service"]["starts"]["3"]["frame"],2)
        self.assertNotIn(b"</script><x>",html)

    def test_network_guard(self):
        for url in ["file:///a","http://example.org","https://localhost","https://127.0.0.1",
                    "https://[::1]","https://u:p@example.org","https://a.b.local",
                    "https://example.org:88","https://example.org\\path","https://example.org/\n"]:
            with self.subTest(url=url),self.assertRaises(ValueError):
                reader.address(url)
        host,path=reader.address("https://example.org/a b?q=тест#here")
        self.assertEqual(host,"example.org")
        self.assertEqual(path,"/a%20b?q=%D1%82%D0%B5%D1%81%D1%82")
        for private in ("192.168.5.1","::1","0.0.0.0","169.254.169.254","fe80::4","10.0.2.5","fd00::3"):
            with patch.object(reader.socket,"getaddrinfo",return_value=[(0,0,0,0,("1.1.1.1",443)),
                      (0,0,0,0,(private,443))]),self.assertRaises(reader.ReaderError):
                reader.resolve("example.org")

    def test_article_extraction_preserves_only_passive_links(self):
        body=b"""<title>Example</title><p>Text</p><a href="/next">go</a>
        <script>secret</script><a href="javascript:bad()">no</a><form>form</form>
        <a href="https://localhost/">bad</a><iframe src="file:///x">hidden</iframe>"""
        with patch.object(reader,"fetch",return_value=("https://example.org/a","text/html","utf8",body)):
            page=reader.read("https://example.org/a")
        self.assertEqual(page["title"],"Example")
        self.assertEqual([v["url"] for v in page["items"]],["https://example.org/next"])
        self.assertEqual(page["text"],"Text go no bad")

    def test_no_audio_streams_and_service_restrictions(self):
        self.assertTrue(reader.silent({"fileformat":"webm","video":{"width":99}},"video/webm"))
        self.assertFalse(reader.silent({"fileformat":"webm","video":1,"audio":{}},"video/webm"))
        self.assertFalse(reader.silent({"streams":[]},"video/ogg"))
        with self.assertRaises(ValueError):
            reader.solar_movies("20090101")
        with self.assertRaises(ValueError):
            reader.perform(dict(action="solar",media="https://example.org/x.ogv"))
        with self.assertRaises(ValueError):
            reader.perform(dict(action="clip",media="https://example.org/m.webm"))
        self.assertEqual(reader.SlowDown("80").seconds,80)
        self.assertEqual(reader.SlowDown("bad").seconds,60)

    def test_search_provider_and_empty_wiki(self):
        with patch.dict(os.environ,{"BADDLE_GOOGLE_KEY":"","BADDLE_GOOGLE_CX":""}),patch.object(reader,"wiki") as wiki:
            reader.google("маятник")
            wiki.assert_called_once_with("маятник","ru")
        with patch.dict(os.environ,{"BADDLE_GOOGLE_KEY":"testkey","BADDLE_GOOGLE_CX":"testcx"}),patch.object(
                reader,"api",return_value={"items":[{"link":"https://example.org","title":"Result"}]}) as api:
            result=reader.google("science")
            self.assertEqual(api.call_args.args[0],"www.googleapis.com")
            self.assertNotIn("testkey",str(result))
            self.assertEqual(result["source"],"Google")

    def test_alphabets_controls_and_screen_persistence(self):
        self.assertEqual((len(EN),len(RU),len(SIGNS)),(33,33,19))
        self.assertEqual(key_contacts("@9,10,-1,73,88,X"),(9,10,73))
        self.assertEqual(key_contacts("ТЕКСТ"),())
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"media").mkdir()
            book={"title":"Альфа","page":"Вода свет небо "*70}
            (root/"media"/"books.json").write_text(json.dumps([book]),encoding="utf8")
            t=Terminal(root)
            self.addCleanup(t.close)
            self.assertIn("image",t.tick())
            self.assertFalse(t.tick())
            with patch("world.terminal.request",side_effect=AssertionError("Network disabled")):
                t.tick([70])
                self.assertEqual(t.request_count,0)
            t.tick([11,1,66,69])
            self.assertEqual(t.query,"А")
            self.assertEqual(t.index,1)
            self.assertEqual(t.page["title"],book["title"])
            saved=t.save()
            self.assertNotIn("items",saved["read"])
            copy=Terminal(root,saved=saved)
            self.addCleanup(copy.close)
            self.assertEqual(copy.save(),saved)
            copy.tick([64,0,11,12,44])
            self.assertEqual(copy.query,"ab0")
            self.assertEqual("".join(wrap_lines("Ж"*300)),"Ж"*300)

    def test_delayed_answers_and_stale_cancel(self):
        with TemporaryDirectory() as temp:
            t=Terminal(temp,online=True)
            self.addCleanup(t.close)
            f=Future()
            with patch.object(t.executor,"submit",return_value=f):
                t.tick([70])
                t.tick([73])
                f.set_result(dict(source="Old",text="Stale",title="Old"))
                t.tick()
            self.assertEqual(t.source,"Библиотека")
            self.assertEqual(t.received,0)
            t.ready=0
            f=Future()
            with patch.object(t.executor,"submit",return_value=f):
                t.tick([70])
                f.set_result(dict(error="Пауза",retry=90))
                t.tick()
                t.ready=0
                t.tick([70])
            self.assertEqual(t.request_count,2)
            self.assertIsNone(t.future)
            self.assertIn("Пауза",t.notice)

    def test_automatic_feed_separate_from_keyboard(self):
        with TemporaryDirectory() as temp:
            t=Terminal(temp,online=True,feed=True)
            self.addCleanup(t.close)
            f=Future()
            with patch.object(t.executor,"submit",return_value=f):
                t.tick()
                self.assertEqual(t.counters()["feed_requests"],1)
                self.assertEqual(t.key_presses,0)
                t.tick([73])
                self.assertFalse(t.feed)
                f.set_result(dict(source="Cancelled",title="Old",text="Outdated"))
                t.tick()
                self.assertEqual(t.feed_received,0)
                self.assertEqual(t.source,"Библиотека")
            offline=Terminal(temp,feed=True)
            self.addCleanup(offline.close)
            offline.tick([74])
            self.assertFalse(offline.feed)
            self.assertEqual(offline.request_count,0)


@skipUnless(os.environ.get("BADDLE_TEST_ROOM")=="1", "requires real Godot rendering")
class LiveTests(TestCase):
    def test_terminal_real_keys_and_display(self):
        with Room("terminal") as room:
            t=Terminal(room.root)
            self.addCleanup(t.close)
            room.display=t.tick()
            before=room.step()
            for _ in range(9):
                sample=room.step(reach=1.)
                room.display=t.tick(key_contacts(sample.query))
            self.assertEqual(sample.state["zone"],"terminal")
            self.assertEqual(t.query,"Е")
            self.assertEqual(t.key_presses,1)
            self.assertEqual(tuple(sample.senses.body),SENSES)
            self.assertGreater(sample.senses.body["touch"],0)
            self.assertNotEqual(before.views[1],sample.views[1])
            room.display=t.tick([71])
            movie1=room.step()
            for _ in range(7):
                room.display=t.tick()
                movie2=room.step()
            self.assertTrue(t.playing)
            self.assertNotEqual(movie1.views[1],movie2.views[1])

    def test_monitor_contact(self):
        with Room("terminal") as room:
            for _ in range(8):
                room.step(lift=1)
            for _ in range(6):
                room.step(drive=1)
            keys=[]
            for _ in range(7):
                keys.extend(key_contacts(room.step(reach=1).query))
            self.assertEqual(keys,[68])

    def test_bench_and_restore_legacy(self):
        with Room("bench") as room:
            frame = room.step()
            self.assertEqual(set(TagCamera().locate(frame.views[1])), {1, 2, 3, 4})
        state = frame.state
        props = state["props"]
        # 23 original props, six pavilion bodies, four bench cartridges.
        self.assertEqual(len(props), 33)
        self.assertEqual(state["tilt"]["book"], 28)
        for count in (23, 27, 33):
            with self.subTest(saved_count=count):
                rows = props[:count] if count != 27 else props[:23] + props[-4:]
                saved = dict(state, props=list(rows))
                if count == 23:
                    saved["pressed"] = state["pressed"][:4]
                else:
                    # Move the first cartridge onto the left service tray.
                    tray = [1.425, *props[-4][0][1:]]
                    saved["props"][-4] = [tray, *props[-4][1:]]
                    # A legacy palm holds the second cartridge. Its saved
                    # index must follow the same mapping as its rigid body.
                    offset = [0., 0., -.21]
                    palm = [a + b for a, b in zip(state["hand"], offset, strict=True)]
                    saved["props"][-3] = [palm, *props[-3][1:]]
                    saved.update(held=count-3, grip=.65, offset=offset)
                with Room(resume=saved) as room:
                    after = room.step().state
                self.assertEqual(len(after["props"]), 33)
                self.assertEqual(after["zone"], "bench")
                np.testing.assert_allclose(after["props"][23][0], props[23][0], atol=.001)
                expected = props[-4][0] if count == 23 else tray
                np.testing.assert_allclose(after["props"][-4][0], expected, atol=.015)
                self.assertEqual(after["held"], -1 if count == 23 else 30)
