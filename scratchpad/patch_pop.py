"""Восстановление ПОПУЛЯЦИИ ОКТАВ без единой корзины: пик — ньютоном, притязание — фишером."""
import io

p = "process/video.py"
s = io.open(p, encoding="utf-8").read()

old = "    _octs = list(range(len(ad.freqs)))"
new = """    _octs = list(range(len(ad.freqs)))
    # OKTAVY NE VYBIRAYUTSYA - oni KLETKI, NASTROENNYE NA SVOYU CHASTOTU, i otvet est PIK ih
    # obshchey POPULYATSII (08-24, ramka Igorya: "vybor oktavy - voobshche nepravilnyy hod;
    # libo vse emerdzhentno, libo biologichno, kak nastroennye kletki").
    # OTVERGNUTO: vybor ("otvechaet ta, chto ruchaetsya silnee") meren i sloman - bank iz tryoh
    #   huzhe LYUBOY svoey oktavy poroznʹ na blizhney polose (+29.0% protiv +9.7 i +18.0), gde
    #   lezhit dve treti kletok. Mehanizm v arifmetike samogo pravila: vouch = 1/(1 + s/|d|),
    #   vblizi |d| velik => vouch -> 1 U VSEH RAZOM, razlichat nechem, vybor stanovitsya SHUMOM.
    # OTVERGNUTO: summa OTSENOK - dvazhdy (tochnostyu 08-23, tsepyu Chen & Qian 08-20), obe
    #   neverny po RODU: oni svodyat svodki. Biologiya skladyvaet AKTIVNOSTI (Ma-Beck-Latham-
    #   Pouget), a otklik binokulyarnoy kletki po disparitetu est avtokorrelyatsiya eyo polya
    #   (Ohzawa-DeAngelis-Freeman 1990): E(d) = sum wi*cos(dphi_i - ki*d).
    # OTVERGNUTO: PEREBOR PO SETKE KANDIDATOV - 256 korzin dayut shag 0.39 setochnogo pikselya
    #   pri sobstvennom pasporte 0.042, VDEVYATERO GRUBEE SEBYA, i vybrasyvayut tot giperakuitet,
    #   kotorym faza zhivyot (pik vyhodil shire perioda tonkoy oktavy: ni merit, ni vybirat
    #   lepestok). U zverya kletok tysyachi; 256 korzin - ne populyatsiya, a eyo ogrublenie.
    # RESHENIE: u summy kosinusov pik beryotsya ANALITICHESKI - E'(d) = sum wi*ki*sin(...) = 0,
    #   nyuton ot chteniya TONKOY oktavy (ono nepreryvno i lokalno odnoznachno). Setki ne nuzhno
    #   vovse, a -E'' v reshenii est FISHEROVA INFORMATSIYA: prityazanie prihodit iz toy zhe
    #   formuly, chto i otvet, i vtorogo chisla ne zavoditsya.
    _acc = []
    _fin = max(_octs, key=lambda i: ad.freqs[i])
    _dfin = None"""
assert s.count(old) == 1
s = s.replace(old, new)

old2 = """        w = env * (coh ** 2) * (kloc ** 2) * alive
        _kd = torch.where(kloc.abs() > 1e-6, kloc, torch.full_like(kloc, float("inf")))
        num = (w * (dpt + dphi / _kd)).sum(0)
        den = w.sum(0)"""
new2 = """        w = env * (coh ** 2) * (kloc ** 2) * alive
        # VES POPULYATSII - AMPLITUDA OTKLIKA s delitelnoy normirovkoy V1, a ne tochnost otsenki.
        #   kloc^2 est Kramer-Rao dlya FAZOVOY OTSENKI, i v summe AKTIVNOSTEY emu mesta net. A bez
        #   normirovki spektr 1/f prirodnyh izobrazheniy otdayot pik GRUBOY oktave: eyo otklik
        #   vsegda moshchnee, i tonkaya ne uspevaet zaostrit pik (mereno: sigma populyatsii 4.08 px
        #   pri pasporte 0.169). Kletka otvechaet na OTNOSITELNYY kontrast - dom etu operatsiyu
        #   uzhe nosit (teksturы, bukvы).
        _wp = (coh ** 2) * alive * env / _box(env, _wl).clamp_min(1e-9)
        _same_o = tuple(_wp.shape[-2:]) == tuple(d.shape)
        _acc.append((_wp, dphi, kloc, _same_o))
        _kd = torch.where(kloc.abs() > 1e-6, kloc, torch.full_like(kloc, float("inf")))
        if fi == _fin:
            _wf = _wp.sum(0).clamp_min(1e-12)
            _dfin = (_wp * (dphi / _kd)).sum(0) / _wf
            if not _same_o:
                _dfin = _up(_dfin, tuple(d.shape))
        den = w.sum(0)"""
assert s.count(old2) == 1
s = s.replace(old2, new2)

old3 = """        d_oct = num / den.clamp_min(1e-12)
        # """
new3 = """        # d_oct = num/den SNYATA: u oktavy net svoey otsenki, est eyo OTKLIK v obshchey populyatsii.
        # """
assert s.count(old3) == 1
s = s.replace(old3, new3, 1)

i0 = s.index("        c_oct = cnum.clamp(0.0, 1.0)")
i1 = s.index("        if probe is not None:\n            cres = cres_oct")
assert "take = v_oct > vouch" in s[i0:i1]
s = s[:i0] + """        c_oct = cnum.clamp(0.0, 1.0)
        p_oct = den
        if tuple(p_oct.shape) != tuple(d.shape):
            c_oct, p_oct = (_up(t, tuple(d.shape)) for t in (c_oct, den))
            if probe is not None:
                cres_oct = _up(cres_oct, tuple(d.shape))
        # Soglasie kopitsya VESOM vklada: eto CHTENIE "naskolko binokulyarna kletka", a ne ves i
        #   ne tochnost - tochnost u populyatsii svoya, iz eyo zhe krivizny.
        conf = conf + c_oct * p_oct
        _wsum = _wsum + p_oct
""" + s[i1:]

s = s.replace("""    conf = torch.zeros_like(d)
    prec = torch.zeros_like(d)""", """    conf = torch.zeros_like(d)
    prec = torch.zeros_like(d)
    _wsum = torch.zeros_like(d)""")
s = s.replace("    vouch = torch.zeros_like(d)  # чьё ручательство сильнее — та октава и отвечает\n", "")

j = s.index("\n", s.index('probe["cres"] = cres')) + 1
s = s[:j] + """
    # OTVET - PIK POPULYATSII, naydennyy nyutonom; PRITYAZANIE - eyo zhe krivizna.
    _dl = torch.zeros_like(d) if _dfin is None else _dfin
    _curv = torch.zeros_like(d)
    for _it in range(3):
        _g = torch.zeros_like(d)
        _h = torch.zeros_like(d)
        for _wpi, _dpi, _kki, _smi in _acc:
            _ai = _dpi - _kki * (_dl if _smi else _up(_dl, tuple(_dpi.shape[-2:])))
            _gi = (_wpi * _kki * torch.sin(_ai)).sum(0)
            _hi = (_wpi * _kki * _kki * torch.cos(_ai)).sum(0)
            _g = _g + (_gi if _smi else _up(_gi, tuple(d.shape)))
            _h = _h + (_hi if _smi else _up(_hi, tuple(d.shape)))
        _curv = _h
        _dl = _dl + torch.where(_h > 1e-9, _g / _h.clamp_min(1e-9),
                                torch.zeros_like(_g)).clamp(-1.0, 1.0)
    _live = _curv > 1e-9
    d = d0 + torch.where(_live, _dl, torch.zeros_like(_dl))
    conf = (conf / _wsum.clamp_min(1e-12)).clamp(0.0, 1.0)
    # FISHEROVA INFORMATSIYA populyatsii: -E'' v reshenii, v teh zhe pikselyah, chto otvet.
    #   Ploskaya populyatsiya => tochnosti net => kletka chestno molchit.
    prec = torch.where(_live, _curv, torch.zeros_like(_curv))
""" + s[j:]

old6 = """    vouch = 1.0 / (1.0 + phase_noise_px() / d.abs().clamp_min(1e-6))"""
new6 = """    # TRETIM NARUZHU IDYOT SOBSTVENNAYA sigma POPULYATSII, a ne ruchatelstvo. Prezhnee
    # vouch = 1/(1 + s0/|d|) est CHISTAYA FUNKTSIYA OT d - fayl sam eto pishet dvumyastami
    # strokami vyshe - i u edinstvennogo zovushchego ono SVYAZYVALOS I NE CHITALOS: myortvyy vozvrat.
    # sigma iz fisherovoy informatsii, zazhata snizu pasportom: tochnee sobstvennogo predela kanal
    # znat ne mozhet, kak by ostro ni stoyal pik.
    sig = torch.where(prec > 0, prec.clamp_min(1e-12).rsqrt() * s,
                      torch.full_like(prec, 1e3)).clamp_min(phase_noise_px())"""
assert s.count(old6) == 1
s = s.replace(old6, new6)
s = s.replace("        d, conf, vouch = (_up(t, _out) for t in (d, conf, vouch))\n    return d, conf, vouch",
              "        d, conf, sig = (_up(t, _out) for t in (d, conf, sig))\n    return d, conf, sig")
s = s.replace("""    d, coh, vouch = got
    return d * (baseline() / bm), coh, vouch""",
              """    d, coh, sig = got
    # sigma privoditsya TEM ZHE mnozhitelem, chto i karta: u lineynogo perevoda oshibka edet s ney.
    return d * (baseline() / bm), coh, sig * abs(baseline() / bm)""")
s = s.replace("    d_st, coh, vouch = got", "    d_st, coh, sig_st = got")
s = s.replace("    p_st = (coh / coh.max().clamp_min(1e-9)) ** 2 / (phase_noise_px() ** 2)",
              """    # STEREO VESITSYA SVOEY sigma - toy zhe formoy, chto i ploskost (p_pl = 1/s^2).
    # Zdes stoyalo (coh/coh.max())^2/s0^2, i v nyom dva defekta razom: ves est KOGERENTNOST
    # ("naskolko binokulyarna kletka"), a ne oshibka - togda kak ploskost ryadom vesitsya chestnoy
    # 1/s^2, to est svideteli skladyvalis na RAZNYH SHKALAH; i normirovka na MAKSIMUM KADRA -
    # priyom, snyatyy u conf 08-14 za prevrashchenie prityazaniya v RANG, - perezhila snyatie zdes.
    p_st = 1.0 / sig_st.clamp_min(1e-6) ** 2""")
io.open(p, "w", encoding="utf-8").write(s)
print("patched")
