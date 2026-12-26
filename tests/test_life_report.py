"""The observer reads both old and new world_life recordings without replaying the world."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from scripts import life_report


class LifeReportTests(TestCase):
    def archive(self, reciprocal):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        run=dict(site="home",source="fixture",web=False)
        if reciprocal:
            run["control"]="reciprocal-mm"
        (root/"run.json").write_text(json.dumps(run),encoding="utf8")
        (root/"status.json").write_text(json.dumps(dict(frames=8,start="2026-01-01",goal=60)),encoding="utf8")
        with BytesIO() as stream:
            Image.new("RGB",(32,18)).save(stream,"JPEG")
            jpeg=stream.getvalue()
        with (root/"timeline.jsonl").open("w",encoding="utf8") as log,(root/"views.bin").open("wb") as views:
            for n in range(1,9):
                stats=dict(zone="home" if n<=4 else "street",region="r",pose=[0.,0.,0.],yaw=0.,hour=12,
                           body=dict(touch=0.,bump=0.),route=0.,touches=int(n>=5),updates=n-1,hits=0,
                           nights=0,motors={"drive":.3})
                if reciprocal:
                    # One interval without change still contributes to the numerator.
                    norms={2:(2,1,1),3:(0,3,3),6:(1,0,1)}.get(n)
                    stats.update(body_s=n*.3,exposure_s=n*.1,intent=[.7]*8,
                                 prediction=dict(zip(("observed","expected","error"),norms)) if norms else None)
                else:
                    stats["surprises"]=n
                entry=dict(n=n,elapsed=(n-1)*.4,offset=views.tell(),sizes=[len(jpeg)]*3,stats=stats,
                           events={},paired=True,assemblies=0,imagery=0,held=0 if n in (3,4) else -1,
                           props=[[0.,0.,0.]])
                log.write(json.dumps(entry)+"\n")
                views.write(jpeg*3)
        return root

    def test_reciprocal_observer_separates_clocks_and_compares_the_same_pairs(self):
        root=self.archive(True)
        # An old fixed-action evaluation is incompatible with persistent drives.
        (root/"evaluation-initial.json").write_text("{}",encoding="utf8")
        dest=root/"report.html"
        life_report.report(root,dest,10)
        data=json.loads(dest.read_text(encoding="utf8").split('id="record">')[1].split("</script>")[0])
        f=data["facts"]
        self.assertEqual(f["prediction"],dict(samples=3,ratio=11/5))
        self.assertEqual([q["prediction"]["ratio"] for q in f["quarters"]],[.25,None,1.,None])
        self.assertEqual([q["prediction"]["samples"] for q in f["quarters"]],[1,1,1,0])
        self.assertNotIn("novel",f["quarters"][0])
        self.assertEqual((f["body_s"],f["exposure_s"]),(2.4,.8))
        self.assertAlmostEqual(f["zone_seconds"]["street"],1.2)
        self.assertEqual(data["rows"][-1][21],.3)
        self.assertEqual(data["rows"][-1][31][0],.7)
        self.assertIsNone(f["evaluation"])
        self.assertFalse(any(title=="Развилка" for _,title,_,_ in f["highlights"]))
        self.assertTrue(any("0.6 с" in hint for _,_,hint,_ in f["highlights"]))

    def test_legacy_frame_columns_and_novelty_counters_are_preserved(self):
        rows,facts=life_report.summarize(self.archive(False))
        self.assertEqual(len(rows[-1]),29)
        self.assertEqual(rows[-1][16],8)
        self.assertEqual([q["novel"] for q in facts["quarters"]],[2]*4)
        self.assertEqual([q["updates"] for q in facts["quarters"]],[1,2,2,2])
        self.assertNotIn("prediction",facts)
        self.assertTrue(any("0.2 с" in hint for _,_,hint,_ in facts["highlights"]))

    def test_interference_and_forecast_error_are_measured_independently(self):
        root=self.archive(True)
        log=root/"timeline.jsonl"
        rows=[json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
        for index, values in ((1,(1,1,0)),(2,(0,0,3)),(5,(0,1,0))):
            rows[index]["stats"]["prediction"].update(zip(("cancelled","residual","unmet"), values))
        log.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
        data,facts=life_report.summarize(root)
        self.assertEqual(data[2][16], [0,3,3,0,0,3])
        self.assertEqual(facts["prediction"]["ratio"],11/5)
        self.assertEqual(facts["prediction"]["interference"],dict(contacts=1,removed=.6))
        self.assertIsNone(facts["quarters"][1]["prediction"]["interference"]["removed"])
