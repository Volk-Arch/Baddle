"""ВЫВОДИТСЯ ЛИ ВЕРТИКАЛЬ ИЗ УДЕЛЬНОЙ СИЛЫ — самопроверка ДО того, как ею что-то кормить.

Три вопроса, и все с известным ответом:
  ① в покое наклон обязан совпасть с ПОСАДКОЙ (−5°), иначе перепутана ось или знак;
  ② он обязан ДЫШАТЬ с подвеской (детектор её замораживает);
  ③ он обязан разойтись с ускорением — это и есть гравито-инерциальная неоднозначность отолита,
     и её надо не спрятать, а ИЗМЕРИТЬ.
"""
import sys, math
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from process.metadrive_world import MetaDriveWorld, _SENSOR_HPR
pin()
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
print(f"посадка объявлена: {-_SENSOR_HPR[1]:+.3f}° вниз\n")
print("  тик   f_вбок   f_вперёд   f_вверх   |f|     наклон вниз   тангаж кузова   g_lon")
rows = []
for i in range(26):
    w.step(0.06, steer=(0.25 if i > 16 else 0.0), throttle=(0.0 if 8 < i <= 16 else 0.45))
    w.render()
    fx, fy, fz = w.spec_force()
    pit = math.degrees(math.atan2(-fy, fz))
    bp = float(w.env.agent.origin.getHpr()[1])
    rows.append((pit, bp, w.g_lon, math.hypot(math.hypot(fx, fy), fz)))
    if i in (2, 8, 12, 20, 25):
        print(f"  {i:3d}  {fx:+7.3f}  {fy:+8.3f}  {fz:+8.3f}  {rows[-1][3]:6.3f}"
              f"    {pit:+7.3f}°      {bp:+7.3f}°     {w.g_lon:+6.2f}")
a = np.asarray(rows)
print(f"\n  ① покой (тики 0-8): наклон {np.median(a[:8,0]):+.3f}° против посадки "
      f"{-_SENSOR_HPR[1]:+.3f}° ⇒ промах {np.median(a[:8,0])-(-_SENSOR_HPR[1]):+.3f}°"
      f" ({math.radians(np.median(a[:8,0])-(-_SENSOR_HPR[1]))*1e3:+.1f} мрад)")
print(f"  ② размах наклона по прогону {a[:,0].max()-a[:,0].min():.3f}°"
      f" · тангаж кузова {a[:,1].max()-a[:,1].min():.3f}°"
      f" · corr(наклон, тангаж) {np.corrcoef(a[:,0], a[:,1])[0,1]:+.3f}")
print(f"  ③ corr(наклон, g_lon) {np.corrcoef(a[:,0], a[:,2])[0,1]:+.3f}"
      f" · |f| медиана {np.median(a[:,3]):.3f} (гравитация 9.810)")
