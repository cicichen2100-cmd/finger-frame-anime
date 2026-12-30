#!/usr/bin/env python3
"""Composite a pair of gesture clips or two registered stills through a 15 s aperture."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess as sp
import sys
import tempfile

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
except ImportError:
    sys.exit("Pillow 9.1+ is required for composition.")

ASSETS = Path(__file__).resolve().parents[1] / "assets"
GUIDE = ASSETS / "motion.mp4"
SIZE = W, H = 1280, 720
FPS, COUNT = 30, 450
SAMPLES = (0, 15, 51, 96, 135, 174, 180, 197, 255, 288, 322, 370, 409, 436, 449)
CREAM = (255, 251, 242)


def executable():
    path = os.getenv("FFMPEG") or os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not path:
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise ValueError("Install FFmpeg or set FFMPEG to its executable.")
    return [path, "-nostdin", "-hide_banner"]


def read_photo(path):
    with Image.open(path) as src:
        if getattr(src, "n_frames", 1) != 1:
            raise ValueError("Use one still image per layer")
        pic = ImageOps.exif_transpose(src)
        if "A" in pic.getbands() or "transparency" in pic.info:
            pic = pic.convert("RGBA")
            bg = Image.new("RGB",pic.size,(245,245,245))
            bg.paste(pic,mask=pic.getchannel("A"))
            return bg
        return pic.convert("RGB")


def prepare_photo(path, target):
    if not target or target.suffix.lower() not in (".jpg",".jpeg"):
        raise ValueError("--prepare-photo requires --out new.jpg")
    pic = read_photo(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as file:
        pic.save(file,format="JPEG",quality=96,subsampling=0)
    return {"status":"needs_media_import","image":str(target),"size":pic.size}


def still_pair(a, b, face):
    """Use one transform for both layers. Extend the sides without stretching a portrait."""
    real, anime = read_photo(a), read_photo(b)
    w,h = real.size
    if abs((anime.width / anime.height)/(w/h) - 1) > .015:
        raise ValueError("Stills have different aspect ratios. Redraw B at A's original framing.")
    if face:
        x,y,width = face
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1):
            raise ValueError("--face expects normalized eye midpoint X Y and head width")
        scale = max(min(W/w,H/h), min(320/(w*width),2*max(W/w,H/h)))
        ox,oy = round(640-x*w*scale),round(252-y*h*scale)
    else:
        scale = min(W/w,H/h)
        ox,oy = round((W-w*scale)/2),round((H-h*scale)/2)
    tw,th = max(1,round(w*scale)),max(1,round(h*scale))
    # Keep one dimension flush and never float a four-sided photo over the fill.
    ox = min(max(0,W-tw),max(min(0,W-tw),ox))
    oy = min(max(0,H-th),max(min(0,H-th),oy))
    bounds = max(0,ox),max(0,oy),min(W,ox+tw),min(H,oy+th)
    left,top,right,bottom = bounds
    if right-left < 120 or bottom-top < 120:
        raise ValueError("Subject area is too small. Check --face or use a tighter source.")
    def place(pic):
        backdrop = ImageOps.fit(pic,(80,45)).filter(ImageFilter.GaussianBlur(6))
        out = backdrop.resize(SIZE,Image.Resampling.BICUBIC)
        region = ((left-ox)*pic.width/tw,(top-oy)*pic.height/th,
                  (right-ox)*pic.width/tw,(bottom-oy)*pic.height/th)
        tile = pic.resize((right-left,bottom-top),Image.Resampling.LANCZOS,box=region)
        out.paste(tile,(left,top))
        return out
    return place(real), place(anime)


def duration(ff, path):
    if not path.is_file():
        raise ValueError(f"Local file missing: {path}")
    meta = sp.run(ff + ["-i", str(path.resolve())], capture_output=True).stderr.decode("utf8", "replace")
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", meta)
    dims = re.search(r"Video: [^\n]*?\b(\d{2,5})x(\d{2,5})\b", meta)
    if not dur or not dims:
        raise ValueError(f"No timed video stream in {path.name}")
    seconds = 3600*int(dur[1]) + 60*int(dur[2]) + float(dur[3])
    if not 14.8 <= seconds <= 15.2 or abs(int(dims[1])/int(dims[2]) - W/H) > .035:
        raise ValueError(f"{path.name}: need one 15 s 16:9 take, got {seconds:.2f} s, {dims[0][-10:]}")
    return seconds


def load_assets():
    track = json.loads((ASSETS / "track.json").read_text(encoding="utf-8-sig"))
    assert_size = track["width"], track["height"], track["fps"], len(track["frame_corners"])
    if assert_size != (W, H, FPS, COUNT):
        raise ValueError("Wrong track size, rate or frame count")
    atlas = Image.open(ASSETS / "type.png").convert("L")
    words = [[] for _ in range(COUNT)]
    for cue in track["subtitles"]:
        color = (183, 6, 10) if cue["style"] == "big" else (245, 227, 197)
        for side, x in (("left", 308), ("right", 972)):
            tile = cue[side]
            if tile:
                alpha = atlas.crop(tile[:4])
                left, top = x - alpha.width // 2, tile[4]
                box = left, top, left + alpha.width, top + alpha.height
                for n in range(cue["start"], cue["end"]):
                    words[n].append((color, box, alpha))
    flash = {n for a,b in track["glitch_frames_inclusive"] for n in range(a,b+1)}
    return track["frame_corners"], words, flash


def interpolate(keys, frame):
    if frame <= keys[0][0]:
        return keys[0][1:]
    for a,b in zip(keys, keys[1:]):
        if frame <= b[0]:
            t = (frame-a[0])/(b[0]-a[0])
            return [x+(y-x)*t for x,y in zip(a[1:], b[1:])]
    return keys[-1][1:]


def calibration(path, track):
    cfg = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(cfg, dict) or set(cfg) - {"sync", "pose", "corners"}:
        raise ValueError("Expected a JSON object with sync, pose and/or corners")
    sync = cfg.get("sync", [[0,0,0], [449,449,449]])
    pose = cfg.get("pose", [[0,0,0,1,0]])
    corners = cfg.get("corners", [])
    for name, keys, size in (("sync",sync,3),("pose",pose,5),("corners",corners,9)):
        prev = -1
        for row in keys:
            if len(row) != size or not all(math.isfinite(v) for v in row):
                raise ValueError(f"Invalid {name} row: {row}")
            if not isinstance(row[0],int) or not prev < row[0] < COUNT:
                raise ValueError(f"{name} frame numbers must increase, range 0..449")
            prev = row[0]
    if not sync or sync[0] != [0,0,0] or sync[-1] != [449,449,449]:
        raise ValueError("sync must include [0,0,0] and [449,449,449]")
    if any(b[i] < a[i] for i in (1,2) for a,b in zip(sync,sync[1:])):
        raise ValueError("Reverse playback is not supported")
    if not pose or any(not .5 <= row[3] <= 2 for row in pose):
        raise ValueError("pose needs a positive scale between 0.5 and 2")
    # Interpolate *offsets* to retain the recorded motion between manual fixes.
    if corners:
        for row in corners:
            if track[row[0]] is None:
                raise ValueError("Correction on a frame without an aperture")
        for lo,hi in ((0,174),(197,449)):
            edits = {lo:[0]*8, hi:[0]*8}
            for f,*xy in corners:
                if lo <= f <= hi:
                    edits[f] = [p-q for p,q in zip(xy,track[f])]
            keys = [[i]+edits[i] for i in sorted(edits)]
            for f in range(lo,hi+1):
                track[f] = [round(x+d) for x,d in zip(track[f],interpolate(keys,f))]
                if any(not 0 <= v < SIZE[k%2] for k,v in enumerate(track[f])):
                    raise ValueError(f"Corner outside image at frame {f}")
    return sync,pose


@contextlib.contextmanager
def frames(ff, path, sec):
    filt = f"setpts=(PTS-STARTPTS)*{15/sec:.10f},fps=30,scale=1280:720:flags=lanczos,setsar=1"
    cmd = ff + ["-v","error","-i",str(path.resolve()),"-map","0:v:0","-an","-vf",filt,
                "-frames:v",str(COUNT),"-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    proc = sp.Popen(cmd, stdout=sp.PIPE)
    last, raw = -1, None

    def get(n):
        nonlocal last, raw
        while last < n:
            block = proc.stdout.read(W*H*3)
            if len(block) != W*H*3:
                if not block and last == COUNT-2 and proc.wait() == 0:
                    last += 1  # One rounding frame at end of a fractional-rate source.
                    break
                raise ValueError(f"{path.name}: decode ended at {last+1}/450")
            raw = block
            last += 1
        return Image.frombytes("RGB", SIZE, raw)

    try:
        yield get
        if proc.wait() != 0:
            raise ValueError(f"Decode failed: {path.name}")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()


def register(img, pose):
    dx,dy,scale,deg = pose
    if not (dx or dy or deg) and scale == 1:
        return img, None
    # Inverse sampling around the eye line. Positive angle is clockwise on screen.
    r = math.radians(deg)
    c,s = math.cos(r)/scale, math.sin(r)/scale
    x,y = 640+dx,252+dy
    matrix = c,s,640-c*x-s*y,-s,c,252+s*x-c*y
    mapped = img.transform(SIZE, Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    valid = Image.new("L",SIZE,255).transform(SIZE, Image.Transform.AFFINE, matrix)
    return mapped, valid


def composite(real, anime, corners, valid):
    if corners is None:
        return real.copy(), False
    points = list(zip(corners[::2],corners[1::2]))
    big = [(2*x,2*y) for x,y in points]
    mask = Image.new("L",(2*W,2*H))
    draw = ImageDraw.Draw(mask)
    draw.polygon(big,fill=255)
    matte = mask.resize(SIZE,Image.Resampling.BOX)
    clipped = False
    if valid is not None:
        clipped = ImageChops.subtract(matte,valid).getbbox() is not None
        matte = ImageChops.darker(matte, valid)
    out = Image.composite(anime,real,matte)
    draw.rectangle((0,0,2*W,2*H),fill=0)
    draw.line(big+big[:1],fill=255,width=4,joint="curve")
    for x,y in big:
        draw.ellipse((x-6,y-6,x+6,y+6),fill=255)
    out.paste(CREAM,(0,0,W,H),mask.resize(SIZE,Image.Resampling.BOX))
    label = ImageDraw.Draw(out)
    for k,(x,y) in enumerate(points):
        left = min(W-67,max(2,x-31))
        top = min(H-16,max(2,y+7 if k>=2 or y<20 else y-18))
        label.text((left,top),f"{x:04d} {y:03d}",fill=CREAM)
    return out, clipped


def glitch(image,n):
    rng = random.Random(n)
    light = n in (20,21,414,415,418,419)
    source = ImageOps.grayscale(image).convert("RGB") if light else image
    if n == 417:
        source = ImageOps.invert(source)
    result = source.copy()
    for _ in range(13):
        y = rng.randrange(H-18)
        strip = source.crop((0,y,W,y+rng.randint(3,18)))
        result.paste(ImageChops.offset(strip,rng.randint(-22,22),0),(0,y))
    return result


def same_media(p,q):
    if p.samefile(q):
        return True
    if p.stat().st_size != q.stat().st_size:
        return False

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for part in iter(lambda:f.read(1024*1024),b""):
                h.update(part)
        return h.digest()
    return digest(p) == digest(q)


def run(opt):
    if opt.prepare_photo:
        if opt.real or opt.anime or opt.stills or opt.check or opt.align or opt.review or opt.face:
            raise ValueError("Use --prepare-photo with --out new.jpg only")
        return prepare_photo(opt.prepare_photo,opt.out)
    ff = executable()
    track, words, flash = load_assets()
    if opt.check:
        if opt.stills:
            sp.run(ff + ["-v","error","-f","lavfi","-i","color=size=1280x720:rate=30",
                         "-frames:v","1","-c:v","libx264","-f","null","-"],check=True,timeout=60)
            return {"ready":True,"mode":"still_window","frames":COUNT,"fps":FPS,"size":SIZE}
        duration(ff,GUIDE)
        test = ff + ["-v","error","-i",str(GUIDE),"-an","-vf","scale=64:36",
                     "-c:v","libx264","-progress","pipe:1","-f","null","-"]
        data = sp.check_output(test, timeout=60)
        if b"frame=450" not in data.splitlines():
            raise ValueError("Expected 450 decoded motion frames")
        return {"ready":True,"guide":str(GUIDE),"frames":COUNT,"fps":FPS,"size":SIZE}
    if not (opt.real and opt.anime and opt.out):
        raise ValueError("Supply --real A.mp4 --anime B.mp4 --out new.mp4")
    if opt.out.suffix.lower() != ".mp4" or (opt.review and opt.review.suffix.lower() not in (".jpg",".jpeg")):
        raise ValueError("Use MP4 output and JPEG review")
    for path in (opt.out,opt.review):
        if path and path.exists():
            raise ValueError(f"Choose a new file, already exists: {path}")
    if same_media(opt.real,opt.anime) or (GUIDE.is_file() and any(same_media(p,GUIDE) for p in (opt.real,opt.anime))):
        raise ValueError("Use two distinct layers. The masked guide is not a take.")
    if opt.stills:
        real,anime = still_pair(opt.real,opt.anime,opt.face)
        ctx_a,ctx_b = contextlib.nullcontext(lambda _:real),contextlib.nullcontext(lambda _:anime)
    else:
        if opt.face:
            raise ValueError("--face is only for --stills")
        ctx_a = frames(ff,opt.real,duration(ff,opt.real))
        ctx_b = frames(ff,opt.anime,duration(ff,opt.anime))
    sync,pose = calibration(opt.align,track)
    if opt.review:
        opt.review.parent.mkdir(parents=True,exist_ok=True)
        review = Image.new("RGB",(3*384,len(SAMPLES)*216))
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    missed = []
    with tempfile.TemporaryDirectory(dir=opt.out.parent) as tmp:
        target = Path(tmp)/"result.mp4"
        cmd = ff+["-v","error","-f","rawvideo","-s","1280x720","-pix_fmt","rgb24","-r","30",
                  "-i","pipe:0","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","17",
                  "-preset","veryfast","-movflags","+faststart",str(target)]
        with ctx_a as a, ctx_b as b:
            with sp.Popen(cmd,stdin=sp.PIPE) as enc:
                for n in range(COUNT):
                    ia,ib = map(round,interpolate(sync,n))
                    base = a(ia)
                    top, valid = register(b(ib),interpolate(pose,n))
                    mix, clipped = composite(base,top,track[n],valid)
                    if clipped:
                        missed.append(n)
                    if not opt.no_captions:
                        for color,box,alpha in words[n]:
                            mix.paste(color,box,alpha)
                    if not opt.no_glitch and n in flash:
                        mix = glitch(mix,n)
                    if opt.review and n in SAMPLES:
                        for k,(name,idx,img) in enumerate((("A",ia,base),("B",ib,top),("OUT",n,mix))):
                            tile = img.resize((384,216),Image.Resampling.LANCZOS)
                            d = ImageDraw.Draw(tile)
                            d.rectangle((0,0,58,16),fill="black")
                            d.text((4,2),f"{name} {idx:03}",fill="white")
                            review.paste(tile,(k*384,SAMPLES.index(n)*216))
                    enc.stdin.write(mix.tobytes())
                enc.stdin.close()
                if enc.wait():
                    raise ValueError("MP4 encoder failed")
        if opt.review:
            review.save(opt.review,quality=92)
        target.replace(opt.out)
    return {"status":"needs_visual_review","mode":"still_window" if opt.stills else "video_pair",
            "out":str(opt.out),"frames":COUNT,
            "clipped_frames":len(missed),"first_clipped":missed[:8]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("real","anime","out","review","align"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--prepare-photo",type=Path,help="Make a fresh RGB JPEG for media re-import")
    p.add_argument("--face",nargs=3,type=float,metavar=("X","Y","WIDTH"),
                   help="Still pair only: normalized eye midpoint and head width")
    for key in ("check","no-captions","no-glitch","stills"):
        p.add_argument("--"+key,action="store_true")
    try:
        print(json.dumps(run(p.parse_args())))
    except (ValueError,TypeError,KeyError,OSError,sp.SubprocessError) as exc:
        sys.exit(f"compose: {exc}")
