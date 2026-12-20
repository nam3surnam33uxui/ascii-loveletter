"""loveletter.py - a love letter drops in, opens, and LOVE YOU flies out of it"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import engine

engine.set_cell(5, 10)                  # a fine ascii grid, small letters
from engine import Field, blit, run, smooth

COLS, ROWS, CW, CH, ART_H = engine.COLS, engine.ROWS, engine.CW, engine.CH, engine.ART_H
NICK = "@nam3surnam33 · 2026"
PALETTE = [(255, 214, 232), (255, 74, 140), (255, 255, 255)]
UNDER = 0.1                            # how much of the painted pixel-art shows under the letters
T_END = 22.9
BODY, SIDE, INSIDE, FLAP_IN = (1.0, 0.8, 0.93, 0.5), (0.86, 0.64, 0.93, 0.36), (0.6, 0.28, 0.68, 0.24), (0.72, 0.42, 0.8, 0.3)
HOT, DARK, PALE, LETTER, EDGE = (1.0, 0.36, 0.62, 0.95), (0.8, 0.08, 0.34, 0.74), (1.0, 0.86, 0.93, 0.92), (1.0, 0.94, 0.97, 1.0), (1.0, 0.3, 0.56, 0.85)
HEART = np.array([[16 * np.sin(a) ** 3, -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a)
                                          - np.cos(4 * a))] for a in np.linspace(0, 2 * np.pi, 48)]) / 32
TL, TR, BL, BR, AP0 = (-200, -135), (200, -135), (-200, 135), (200, 135), (0, 10)   # the envelope, 400 x 270
ON_ENV = [(0, -30, 96, 2.35, HOT), (-155, 45, 36, 2.65, DARK), (-60, 95, 48, 2.9, HOT),
          (95, -78, 38, 3.15, DARK), (145, 15, 50, 3.4, DARK)]                     # x, y, width, pops at, colour
WORD = "LOVEYOU"
SLOTS = [(360 + (k - 1.5) * 88, 178) for k in range(4)] + [(360 + (k - 1) * 88, 290) for k in range(3)]
LAUNCH, GAP, FLIGHT = 6.1, 0.5, 2.1     # first letter leaves, one every 0.5 s, 2.1 s in the air
N_BEAD, HC, HK = 46, (360, 236), 14.6    # beads that draw the big heart, its centre and size
BEAD0, BEAD_GAP, BEAD_FLY = 11.7, 0.115, 1.7
FLY = np.random.default_rng(8).random((72, 7))
BEADR = np.random.default_rng(9).random((N_BEAD, 3))
NOISE = np.random.default_rng(3).random((ROWS, COLS))


def letter_masks():                              # big bold letters, and a fat edge around each
    font = ImageFont.truetype(engine.MONO_B, 124)
    out = []
    for ch in WORD:
        im = Image.new("L", (110, 140), 0)
        ImageDraw.Draw(im).text((55, 70), ch, font=font, fill=255, anchor="mm")
        m = np.asarray(im, np.float32) / 255
        ring = np.clip(cv2.dilate(m, np.ones((11, 11), np.uint8)) - m, 0, 1)
        out.append((m, ring))
    return out


MASKS = letter_masks()


def beat(t):                                    # the big heart's pulse, once it is drawn
    return float(np.exp(-((((t - 16.4) / 0.83) % 1.0 - 0.04) / 0.07) ** 2) * smooth((t - 16.4) / 0.2))


def ease_back(x):                               # springs past 1 and settles
    x = np.clip(x, 0, 1)
    return 1 + 2.70158 * (x - 1) ** 3 + 1.70158 * (x - 1) ** 2


def pose(t):                                    # where the envelope is: drops in, shakes, slides down
    u = np.clip((t - 0.4) / 2.4, 0, 1)
    off, sq = 620 * np.exp(-3.4 * u) * np.cos(5.2 * u), 0.12 * np.exp(-3.4 * u) * np.sin(5.2 * u)
    a = smooth((t - 3.9) / 1.0) * (1 - smooth((t - 5.1) / 0.15))
    s2 = smooth((t - 6.9) / 1.8)
    kick = 0.05 * np.exp(-((t - 5.3) / 0.12) ** 2)
    return dict(cx=360 + 5 * a * np.sin(52 * t), cy=395 + 190 * s2 + off, sc=1 - 0.28 * s2,
                sx=1 - 0.8 * sq + kick, sy=1 + sq - kick, rot=0.06 * a * np.sin(36 * (t - 3.9)))


def to_screen(p, ps):                           # envelope px -> screen px
    p = np.asarray(p, float) * [ps["sc"] * ps["sx"], ps["sc"] * ps["sy"]]
    c, s = np.cos(ps["rot"]), np.sin(ps["rot"])
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1) + [ps["cx"], ps["cy"]]


def mouth(t):                                   # where letters come out
    return to_screen([[0, -128]], pose(t))[0]


def flap_angle(t):                              # the flap swings up and over
    u = np.clip((t - 5.2) / 1.0, 0, 1)
    th = np.pi * (1 - (1 - u) ** 3)
    return float(th + (0.07 * np.exp(-5 * (t - 6.2)) * np.sin(15 * (t - 6.2)) if t > 6.2 else 0))


def col(c, k=1.0):
    return tuple(float(v * k) for v in (c[0] * c[3], c[1] * c[3], c[2] * c[3]))


def poly(cv, pts, c, k=1.0):
    cv2.fillPoly(cv, [(np.asarray(pts) * 16).astype(np.int32).reshape(-1, 1, 2)], col(c, k), cv2.LINE_8, 4)


def edge(cv, a, b, w, k=0.0):
    cv2.line(cv, tuple((np.asarray(a) * 16).astype(int)), tuple((np.asarray(b) * 16).astype(int)),
             (k, k, k), max(1, int(w)), cv2.LINE_8, 4)


def heart_at(cv, x, y, w, c, h=None, k=1.0):     # a pixel-art heart: dark rim, bright body, a shine
    h = w if h is None else h
    pts = HEART * [w, h] + [x, y]
    poly(cv, HEART * [w * 1.16, h * 1.16] + [x, y + 0.02 * h], DARK if c is not DARK else (0.5, 0.04, 0.2, 0.7), k)
    poly(cv, pts, c, k)
    if c is HOT:
        poly(cv, HEART * [w * 0.5, h * 0.42] + [x - 0.12 * w, y - 0.16 * h], (1.0, 0.72, 0.84, 0.95), k)


def envelope(cv, t):                            # the letter: body, flap, hearts, black lines
    ps, th = pose(t), flap_angle(t)
    T = lambda pts: to_screen(pts, ps)
    cth, sc = np.cos(th), ps["sc"]
    poly(cv, T([TL, TR, BR, BL]), BODY)
    poly(cv, T([TL, BL, AP0]), SIDE)
    poly(cv, T([TR, BR, AP0]), SIDE)
    if th > 0.02:                                                # the opening, glowing inside
        g = float(smooth((th - 0.3) / 1.6))
        poly(cv, T([TL, TR, AP0]), (1.0, 0.5 + 0.2 * g, 0.72, 0.2 + 0.26 * g))
    ya = -135 + 145 * cth
    poly(cv, T([TL, TR, (0, ya)]), BODY if cth > 0 else FLAP_IN)
    for a, b in ((TL, (0, ya)), (TR, (0, ya))):
        edge(cv, T(a), T(b), 5 * sc)
    for a in (BL, BR):
        edge(cv, T(a), T(AP0), 4 * sc)
    box = T([TL, TR, BR, BL, TL])
    for i in range(4):
        edge(cv, box[i], box[i + 1], 4 * sc)
    for i, (x, y, w, t0, c) in enumerate(ON_ENV):
        pop = float(ease_back((t - t0) / 0.5))
        if i == 0:                                               # the big one rides the flap
            if cth > 0.08 and pop > 0:
                beat = 1 + 0.1 * np.sin(14 * (t - 3.9)) * smooth((t - 3.9) / 1.0) * (t < 5.2)
                heart_at(cv, *T([(x, -135 + 105 * cth)])[0], w * sc * pop * beat, c, w * sc * pop * cth * beat)
        elif pop > 0:
            heart_at(cv, *T([(x, y)])[0], w * sc * pop, c)


def rays(cv, t):                                # light fanning out of the open flap
    g = float(smooth((flap_angle(t) - 0.6) / 1.5)) * (0.55 + 0.45 * np.sin(5 * t))
    if g <= 0.02:
        return
    m = mouth(t)
    for k in range(11):
        a = -np.pi / 2 + (k - 5) * 0.2 + 0.04 * np.sin(2 * t + k)
        w = 0.05 + 0.03 * np.sin(3 * t + 2 * k)
        poly(cv, [m, m + 520 * np.array([np.cos(a - w), np.sin(a - w)]), m + 520 * np.array([np.cos(a + w), np.sin(a + w)])],
             (1.0, 0.5, 0.74, 0.26), g * 0.7)


def curve(i):                                   # where bead i sits on the big heart
    j, side = i // 2, i % 2
    a = np.pi + (1 if side else -1) * np.pi * (j + 0.5) / (N_BEAD // 2)
    return np.array([HC[0] + 16 * np.sin(a) ** 3 * HK,
                     HC[1] - (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) * HK])


def fly(p0, p1, p2, u, wob=0.0):                # a swooping path with a little spiral
    u = float(np.clip(u, 0, 1))
    s = 1 - (1 - u) ** 2.4
    p = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s * s * p2
    d = (p2 - p0) / (np.linalg.norm(p2 - p0) + 1e-9)
    return p + np.array([-d[1], d[0]]) * wob * np.sin(2 * np.pi * 1.6 * u) * (1 - u)


def letter_at(i, t):                            # where letter i is, how big, how turned
    t0 = LAUNCH + GAP * i
    u = (t - t0) / FLIGHT
    if u < 0:
        return None
    side = 1 if i % 2 else -1
    p2 = np.array(SLOTS[i], float)
    p0 = mouth(t0)
    p1 = np.array([p2[0] + side * (150 + 30 * (i % 3)), 30 + 25 * (i % 2)])
    pos = fly(p0, p1, p2, u, 26 * side)
    uu = float(np.clip(u, 0, 1))
    sc = 0.28 + 0.72 * (1 - (1 - uu) ** 2)
    rot = side * 2 * np.pi * (1 + i % 2) * (1 - uu) ** 1.6
    tau = max(0.0, t - t0 - FLIGHT)
    sc *= 1 + 0.2 * np.exp(-6 * tau) * np.cos(16 * tau) + 0.07 * beat(t)
    pos = pos + [0, -14 * np.exp(-5 * tau) * abs(np.sin(10 * tau))
                 + 9 * np.sin(2.6 * (t - 0.32 * i)) * float(smooth((tau - 0.6) / 1.0))]
    return pos, sc, rot, float(smooth(u / 0.08)), u


def put(cv, mask, ring, pos, sc, rot, k, glow=0.0):   # stamp a turned, scaled letter
    M = cv2.getRotationMatrix2D((55, 70), np.degrees(rot), sc)
    M[:, 2] += np.asarray(pos) - [55, 70]
    corners = cv2.transform(np.array([[[0, 0], [110, 0], [110, 140], [0, 140]]], np.float32), M)[0]
    x0, y0 = np.floor(corners.min(0)).astype(int), None
    x0, y0 = int(np.floor(corners[:, 0].min())), int(np.floor(corners[:, 1].min()))
    x1, y1 = int(np.ceil(corners[:, 0].max())), int(np.ceil(corners[:, 1].max()))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 720), min(y1, ART_H)
    if x1 <= x0 or y1 <= y0:
        return
    M2 = M.copy()
    M2[:, 2] -= [x0, y0]
    w = cv2.warpAffine(mask, M2, (x1 - x0, y1 - y0))[..., None]
    r = cv2.warpAffine(ring, M2, (x1 - x0, y1 - y0))[..., None]
    roi = cv[y0:y1, x0:x1]
    roi[:] = roi * (1 - r * k) + np.array(col(EDGE)) * r * k
    roi[:] = roi * (1 - w * k) + np.array(col(LETTER, 0.9)) * w * k


def flyers(cv, t):                              # little hearts that burst out and float away
    n = 0
    for i, (a, b, c_, d, e, f, g) in enumerate(FLY):
        t0 = 6.3 + 0.2 * i + 0.08 * f
        age = t - t0
        if not 0 < age < 3.4:
            continue
        m = mouth(t0)
        ang = -np.pi / 2 + (a - 0.5) * 1.9
        sp = 170 + 150 * b
        x = m[0] + np.cos(ang) * sp * (1 - np.exp(-1.7 * age)) / 1.7 + 16 * np.sin(2.1 * age + 6.28 * c_)
        y = m[1] + np.sin(ang) * sp * (1 - np.exp(-1.7 * age)) / 1.7 - 30 * age
        k = float(smooth(age / 0.2) * smooth((3.4 - age) / 1.0))
        heart_at(cv, x, y, 18 + 24 * d, (HOT, PALE, DARK)[int(e * 3) % 3], k=k)
        n += k > 0.3
    return n


def beads(cv, t):                               # tiny hearts that swirl up and draw a big heart
    n = 0
    for i in range(N_BEAD):
        j = i // 2
        t0 = BEAD0 + BEAD_GAP * j
        u = (t - t0) / BEAD_FLY
        if u < 0:
            continue
        p2, p0 = curve(i), mouth(t0)
        p1 = np.array([(p0[0] + p2[0]) / 2 + (1 if i % 2 else -1) * (120 + 90 * BEADR[i, 0]), min(p0[1], p2[1]) - 110 - 60 * BEADR[i, 1]])
        pos = fly(p0, p1, p2, u, 18 * (1 if i % 2 else -1))
        w = 16 + 14 * float(smooth(u * 1.2))
        if u >= 1:                                               # settled: a wave of glow runs round it
            wave = max(0.0, np.sin(2 * np.pi * (0.6 * t - i / N_BEAD * 1.5))) ** 3
            w *= 1 + 0.3 * wave + 0.25 * beat(t)
        heart_at(cv, pos[0], pos[1], w, HOT if i % 3 else PALE, k=float(smooth(u / 0.1)))
        n += 1
    return n


def backdrop(cv, t):                            # a soft heart of light that fills in behind the words
    a = float(smooth((t - 16.0) / 1.4))
    if a > 0:
        pts = np.array([[HC[0] + 16 * np.sin(q) ** 3 * HK, HC[1] - (13 * np.cos(q) - 5 * np.cos(2 * q) - 2 * np.cos(3 * q) - np.cos(4 * q)) * HK]
                        for q in np.linspace(0, 2 * np.pi, 80)])
        poly(cv, pts, (1.0, 0.2, 0.45, 0.2), a * (1 + 0.25 * beat(t)))
        c = np.array(HC, float)                                  # ripples leave it on every beat
        k0 = int(np.floor((t - 16.4) / 0.833))
        for k in range(k0 - 2, k0 + 1):
            q = t - (16.4 + 0.833 * (k + 0.04))
            if k >= 0 and 0 < q < 1.7:
                cv2.polylines(cv, [((c + (pts - c) * (1.05 + 0.9 * q ** 0.8)) * 16).astype(np.int32).reshape(-1, 1, 2)], True,
                              col((1.0, 0.36, 0.62, 0.7), (1 - q / 1.7) ** 1.6), 3, cv2.LINE_8, 4)


def glow(t, letters):                           # aura, sparks, a flash when it opens
    img = np.zeros((ART_H, 720, 3), np.float32)
    ps = pose(t)
    g = float(smooth((flap_angle(t) - 0.3) / 1.5))
    if t > 1.5:
        blit(img, ps["cx"], ps["cy"] + 150 * ps["sc"], 210 * ps["sc"], np.array([1.0, 0.25, 0.5]) * 0.12)
    if g > 0:
        m = mouth(t)
        blit(img, m[0], m[1] - 20, 140, np.array([1.0, 0.5, 0.66]) * 0.2 * g * (0.8 + 0.2 * np.sin(7 * t)))
    if t > 5.25:
        m = mouth(5.25)
        blit(img, m[0], m[1], 300, np.array([1.0, 0.45, 0.65]) * 0.22 * np.exp(-(t - 5.25) * 3.4))
    for k in range(30):
        r = np.random.default_rng(300 + k)
        y = ART_H + 20 - (t * (12 + 28 * r.random()) + 760 * r.random()) % 760
        x = 360 + (r.random() - 0.5) * 660 + 16 * np.sin(t * (0.6 + r.random()) + 7 * r.random())
        tw = 0.5 + 0.5 * np.sin(t * (1 + 2 * r.random()) + 6 * r.random())
        blit(img, x, y, 1.6, np.array([1.0, 0.7, 0.85]) * 0.5 * tw * float(smooth(t / 1.5)))
    for i, (pos, u) in enumerate(letters):
        if u < 1:                                                # sparkles trail the flying letters
            for q in range(5):
                rr = np.random.default_rng(1000 * i + q + int(t * 20))
                blit(img, pos[0] + (rr.random() - 0.5) * 70, pos[1] + (rr.random() - 0.5) * 70, 2.0,
                     np.array([1.0, 0.85, 0.9]) * 0.8)
        shine = np.exp(-((((t - 12.0 - 0.3 * i) / 4.0) % 1.0 - 0.0) * 4.0) ** 2) if t > 12 else 0
        blit(img, pos[0], pos[1], 40, np.array([1.0, 0.4, 0.62]) * (0.05 + 0.22 * shine) * float(smooth((t - 6.5) / 1.5)))
    return img


def render(t):
    cv = np.zeros((ART_H, 720, 3), np.float32)
    rays(cv, t)
    backdrop(cv, t)
    n_h = flyers(cv, t)
    envelope(cv, t)
    letters = []
    for i in range(7):
        st = letter_at(i, t)
        if st is None:
            continue
        pos, sc, rot, a, u = st
        for q in range(3, 0, -1):                                # a fading trail behind a flying letter
            gh = letter_at(i, t - 0.035 * q)
            if u < 1 and gh is not None:
                put(cv, *MASKS[i], gh[0], gh[1], gh[2], 0.2 / q * gh[3])
        put(cv, *MASKS[i], pos, sc, rot, a)
        letters.append((pos, u))
    n_b = beads(cv, t)
    fade = float(1 - smooth((t - T_END) / 0.9))
    small = cv2.resize(cv, (COLS, ROWS), interpolation=cv2.INTER_AREA)
    lum = small.max(-1)
    rgb = np.clip(small / np.maximum(lum, 1e-4)[..., None], 0, 1)
    lum = np.clip(lum + 0.11 * (NOISE - 0.5) * (lum > 0.05), 0, 1)
    f = Field(lum * (lum >= 0.07) * fade, rgb, None, (glow(t, letters) + UNDER * cv) * fade, calm=True)
    f.info = dict(hearts=n_h + n_b, letters=len(letters), flap=int(np.degrees(flap_angle(t))), beads=n_b)
    return f


def arrive(t, u):                               # the letter drops in and pops its hearts
    f = render(t)
    f.stats = dict(flap=f"{f.info['flap']}°", hearts=min(5, max(0, int((t - 2.3) / 0.3))), letters=0)
    return f


def open_(t, u):                                # it shakes, the flap swings, light pours out
    f = render(t)
    f.stats = dict(flap=f"{f.info['flap']}°", letters=f.info["letters"], hearts=f.info["hearts"])
    return f


def flight(t, u):                               # LOVE YOU flies out and lands
    f = render(t)
    f.stats = dict(letters=f.info["letters"], hearts=f.info["hearts"], beads=f.info["beads"])
    return f


def finale(t, u):                               # a heart of hearts closes round the words
    f = render(t)
    f.stats = dict(beads=f.info["beads"], hearts=f.info["hearts"], letters=f.info["letters"])
    return f


arrive.walk, open_.walk = ["pose", "envelope"], ["flap_angle", "letter_at"]
flight.walk, finale.walk = ["flyers", "fly"], ["beads", "curve"]
open_.__name__ = "open"
SCENES = [(arrive, 5.0), (open_, 4.8), (flight, 7.4), (finale, 6.6)]
if __name__ == "__main__":
    run(__file__, SCENES, NICK, PALETTE)
