"""Create report figures and a narrated-by-caption replay from recorded data."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from simulate import OUT, POLICIES

ROOT = OUT.parent
INK, MUTED, TEAL, CORAL, BLUE = "#192b3d","#536677","#087f76","#c65334","#305f9b"
NAMES = ("Periodic scan","Feedback gimbal","Mobile + gimbal")


def font(size):
    paths = ("/System/Library/Fonts/Supplemental/Arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def label(d,xy,s,size=17,color=INK):
    d.text(xy,s,font=font(size),fill=color)


def replay(data,k):
    im = Image.new("RGB",(1000,450),"#f4f6f5")
    d = ImageDraw.Draw(im)
    label(d,(22,12),"Tracking a turning target past an opaque box",29)
    label(d,(24,52),f"Paired trial 01    |    t = {k*0.2:04.1f} s    |    5 Hz observations",17,MUTED)
    for j,rows in enumerate(data):
        row = rows[k]
        ox = 18+328*j
        d.rectangle((ox,90,ox+315,358),fill="white")
        label(d,(ox+10,99),NAMES[j],21)
        def xy(x,y):
            return (ox+156+12*x,225-12*y)
        p = xy(row[1],row[2])
        base = xy(row[5],row[6])
        est = xy(row[3],row[4])
        d.rectangle((*xy(-1.4,1.2),*xy(1.4,-0.8)),fill="#778696")
        if k:
            for ia,col in [(1,"#dba08e"),(5,"#74b6a8")]:
                d.line([xy(r[ia],r[ia+1]) for r in rows[:k+1]],fill=col,width=2)
        d.line((base,p),fill=TEAL if row[9] else "#bdc6cd",width=2)
        bx,by=base
        d.ellipse((bx-5,by-5,bx+5,by+5),fill=TEAL)
        # Camera optical axis projected onto the world ground plane.
        d.line((bx,by,bx+18*np.sin(row[7]),by+18*np.cos(row[7])),fill=TEAL,width=3)
        px,py=p
        d.ellipse((px-4,py-4,px+4,py+4),fill=CORAL)
        ex,ey=est
        d.line((ex-5,ey-5,ex+5,ey+5),fill=BLUE,width=2)
        d.line((ex-5,ey+5,ex+5,ey-5),fill=BLUE,width=2)
        label(d,(ox+10,290),"Observation   "+("available" if row[9] else "missing"),17,TEAL if row[9] else CORAL)
        label(d,(ox+10,322),f"Position error   {row[12]:.2f} m",16)
    label(d,(24,371),"Green: robot and camera heading     Orange: true target     Blue cross: estimate     Gray: obstacle",16)
    captions = ["Scan follows a clock. Feedback points toward the predicted target.",
                "The mobile controller also scores reachable viewpoints for visibility and range.",
                "The box can block a fixed sight line even when the camera points at the target.",
                "During missed observations, the filter extrapolates. The cross shows its estimate."]
    label(d,(24,408),captions[min(k//40,3)],17)
    return im


def error_plot(data):
    im=Image.new("RGB",(960,330),"white")
    d=ImageDraw.Draw(im)
    label(d,(15,8),"Ground-position error during the turning trial",23)
    limit=np.ceil(max(r[:,12].max() for r in data))
    xy=lambda t,e:(70+850*t/31,260-185*e/limit)
    for e in np.linspace(0,limit,5):
        _,y=xy(0,e)
        d.line((70,y,920,y),fill="#d9dfe3")
        label(d,(12,y-10),f"{e:.1f} m",14)
    for t in (0,5,10,15,20,25,30):
        x,_=xy(t,0)
        label(d,(x-6,267),f"{t}s",14)
    for i,(r,col) in enumerate(zip(data,(CORAL,BLUE,TEAL))):
        d.line([xy(t,e) for t,e in r[:,[0,12]]],fill=col,width=3)
        label(d,(90+i*270,301),NAMES[i],16,col)
    return im


def write_mp4(frames, path, fps):
    """H.264 MP4, same codec settings as the midterm pt_motion.mp4."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to write the MP4")
    path = Path(path)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i, frame in enumerate(frames):
            frame.save(folder / f"frame_{i:04d}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(folder / "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )


if __name__=="__main__":
    data=[np.loadtxt(OUT/f"turn_{p}.csv",delimiter=",",skiprows=1) for p in POLICIES]
    frames=[replay(data,k) for k in range(0,len(data[0]),2)]
    frames[0].save(ROOT/"tracking.gif",save_all=True,append_images=frames[1:],duration=160,loop=0,optimize=True)
    # Full trial at 8 fps. The GIF keeps every second sample for a shorter preview.
    write_mp4([replay(data,k) for k in range(len(data[0]))], ROOT/"tracking.mp4", fps=8)
    error_plot(data).save(OUT/"errors.png")
    from report_plots import build
    build()
