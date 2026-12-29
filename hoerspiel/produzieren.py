"""Vertont skript.md mit Piper-Stimmen.  python produzieren.py STIMMENORDNER AUSGABE.mp3"""
import re, subprocess, sys, os
import numpy as np
from piper import PiperVoice, SynthesisConfig
# "Missing phoneme" (Cedille) ist harmlos: Die Stimmen sind so trainiert. Mit ç klingt "ich" falsch.
SR = 44100
# Rolle: (Stimme, Tonhöhe, Dehnung, Panorama -1..1)
ROLLEN = {
 "ERZÄHLERIN": ("kerstin-low", .97, 1.08, 0), "ZGRAGGEN": ("kerstin-low", .97, 1.0, -.15),
 "AMSTUTZ": ("thorsten-high", .97, 1.03, .3), "PEREIRA": ("eva_k-x_low", 1.08, 1.0, .3),
 "NACHBAR": ("thorsten-high", 1.13, 1.0, .3), "ODERMATT": ("eva_k-x_low", .9, 1.08, .35),
 "BÜRKI": ("karlsson-low", .92, 1.1, .4)}
# Aussprachehilfen: Schweizer ss -> ß, wo der Vokal lang ist, u. a.
AUS = {"Strasse": "Straße", "grüsste": "grüßte", "grüsst": "grüßt", "gegrüsst": "gegrüßt", "Gruss": "Gruß",
 "Fuss": "Fuß", "ausser": "außer", "Grösse": "Größe", "grossen": "großen", "gestossen": "gestoßen",
 "Busse": "Buße", "Dreissig": "Dreißig", "sass": "saß", "Zgraggen": "Zgraagen", "Amstutz": "Amm-Stutz"}
stimmen = {}
def ffmpeg_filter(x, sr, f):
    r = subprocess.run(["ffmpeg","-v","error","-f","s16le","-ar",str(sr),"-ac","1","-i","-","-af",f,
        "-ar",str(SR),"-ac","1","-f","f32le","-"], input=x.tobytes(), capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)
def sprich(rolle, text):
    name, ton, dehn, pan = ROLLEN[rolle]
    if name not in stimmen: stimmen[name] = PiperVoice.load(f"{sys.argv[1]}/{name}.onnx")
    for a, b in AUS.items(): text = re.sub(rf"\b{a}\b", b, text)
    v = stimmen[name]
    teile = [c.audio_int16_array for c in v.synthesize(text, SynthesisConfig(length_scale=dehn))]
    sr = v.config.sample_rate; luecke = np.zeros(int(.22*sr), np.int16)
    x = np.concatenate([t for p in teile for t in (p, luecke)][:-1])
    y = ffmpeg_filter(x, sr, f"asetrate={int(sr*ton)},aresample={SR},atempo={1/ton:.4f},highpass=f=70")
    y = y * (.09 / (np.sqrt(np.mean(y[np.abs(y) > .01]**2)) + 1e-6))
    if rolle != "ERZÄHLERIN":  # kleiner Raumhall für Szenen
        z = np.pad(y, (0, SR//4))
        for ms, g in ((23,.16),(41,.11),(67,.07),(103,.04)):
            d = SR*ms//1000; z[d:d+len(y)] += g*y
        y = z
    return np.stack([y*np.sqrt((1-pan)/2), y*np.sqrt((1+pan)/2)], 1) * 1.41
def ton(f, dauer, g, abkling):
    t = np.arange(int(dauer*SR))/SR
    return g*np.exp(-t*abkling)*(np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t)+.12*np.sin(6*np.pi*f*t))*np.minimum(1, t/.006)
def musik(n, lang):
    """Eigenes Motiv: gezupfter Bass, gedämpfte Vibraphon-Töne, Besen."""
    beat = .46; takte = 4 if lang else 2; out = np.zeros(int((takte*4*beat+2.5)*SR)); rng = np.random.default_rng(n)
    def add(b, x, ): i = int(b*beat*SR); out[i:i+len(x)] += x[:len(out)-i]
    bass = [50,53,57,56, 55,58,62,61, 57,55,53,52, 50,57,50,50]
    mel = [(0.66,69),(1.66,72),(2.5,68),(4.66,70),(6,65),(8.66,72),(9.66,69),(10.66,64),(12.66,65),(13.5,62)]
    hz = lambda m: 440*2**((m-69)/12)
    for i in range(takte*4):
        add(i, ton(hz(bass[(i+4*n)%16 if not lang else i]-12), .9, .22, 4))
        for b,g in ((i,.02),(i+.66,.012)) if i%2 else ((i,.012),):
            r = np.diff(rng.standard_normal(int(.12*SR)+1)); add(b, g*r*np.exp(-np.arange(len(r))/SR*30))
    for b,m in mel:
        if b < takte*4-1: add(b, ton(hz(m), 1.8, .09, 2.5))
    add(takte*4, ton(hz(38), 2.4, .22, 1.6)); add(takte*4, ton(hz(65), 2.4, .07, 1.6)); add(takte*4, ton(hz(69), 2.4, .06, 1.6))
    return np.stack([out, out], 1)*.8
zeilen = [z.strip() for z in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skript.md"))]
stuecke, n, vorher = [], 0, None
total = zeilen.count("[MUSIK]")
for z in zeilen:
    m = re.match(r"([A-ZÄÖÜ]+): (.+)", z)
    if z == "[MUSIK]":
        stuecke += [np.zeros((SR//2,2)), musik(n, n in (0, total-1)), np.zeros((SR//5,2))]; n += 1; vorher = None
    elif m and m[1] in ROLLEN:
        if vorher:
            pause = .7 if "ERZÄHLERIN" in (vorher, m[1]) else .28
            stuecke.append(np.zeros((int(pause*SR),2)))
        stuecke.append(sprich(m[1], m[2])); vorher = m[1]
x = (np.clip(np.concatenate(stuecke), -1, 1)*32767).astype(np.int16)
subprocess.run(["ffmpeg","-y","-v","error","-f","s16le","-ar",str(SR),"-ac","2","-i","-","-af","loudnorm=I=-17:TP=-1.5",
  "-ar",str(SR),"-b:a","128k","-metadata","title=Der Mann, der plötzlich grüsste","-metadata","album=Ermittlungen Zgraggen",sys.argv[2]], input=x.tobytes(), check=True)
print(f"{len(x)/SR/60:.1f} min")
