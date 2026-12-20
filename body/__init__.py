"""Тело — своё движение и голова (`self_motion`), вестибуляр, сердце, орган акта — звенья, мышцы, страх (`acts`), свидетели
ближнего (`witnesses`), пространство тела и путь (`path`) (`docs/brain-map.ru.md`, «Моторика»)."""
from types import SimpleNamespace


def wire(crystal, *, ear=None, eye=None, skin=None, balance=None, heart=None,
         voice=None, motor=None, gaze=None):
    """Один контакт на сигнал. Имена органов остаются снаружи кристалла."""
    r = abs(crystal.xyz).max()
    site = crystal.contact
    ports = SimpleNamespace(ear=site(-r, 0, 0), eye=site(0, -r, 0), skin=site(0, 0, -r),
                            balance=site(0, -r, r/2), heart=site(r/2, 0, -r),
                            voice=site(r, 0, 0), motor=site(0, r, 0), gaze=site(0, 0, r))
    if len(set(vars(ports).values())) != len(vars(ports)):
        raise ValueError("На поверхности тела не хватает отдельных контактов")
    for i, signal in ((ports.ear, ear), (ports.eye, eye), (ports.skin, skin),
                      (ports.balance, balance), (ports.heart, heart)):
        if signal is not None:
            crystal.connect(i, signal)
    for i, receive in ((ports.voice, voice), (ports.motor, motor), (ports.gaze, gaze)):
        if receive is not None:
            crystal.outlet(i, receive)
    return ports
