"""Render a matched learned pair and a separate successful training reference."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.append("/workspace/pydeps51")
import h5py


def main():
    study=Path(__file__).resolve().parent/"shape-flow-v1"
    src=Path("/workspace/outputs/shape-flow-v1")
    label=sys.argv[1] if len(sys.argv)>1 else "clip-frames"
    assert Path(label).name==label
    output=study/label
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):raise FileExistsError(output)
    paths=[next((src/"shape-mentor-0").glob("*/*/episode.hdf5"))]
    paths+=sorted((src/"shape-pair-4").glob("*/*/episode.hdf5"))
    assert len(paths)==3
    sources=[];files=[]
    for path in paths:
        spec=json.loads((path.parent/"parameters.json").read_text())
        assert spec["bottle_shape"]=="round_shoulder" and spec["expected_stop"]=="cup_near_full" and not spec["swapped"]
        if sources and len(sources)==2:
            for k in ("cup_world","source_xy","seed","cup_initial_ml","initial_ml"):assert spec[k]==sources[1]["spec"][k]
        f=h5py.File(path,"r");files.append(f);d=f["data/demo_0"]
        samples=json.loads((path.parent/"samples.json").read_text())
        sources.append(dict(spec=spec,images=d["next_obs/task_image"],time=d["next_time"][:],samples=samples))
    font_dir=Path("/usr/share/fonts/truetype/dejavu")
    if not (font_dir/"DejaVuSans.ttf").is_file():font_dir=study/"fonts"
    def font(size,bold=False):
        return ImageFont.truetype(str(font_dir/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)
    headers=["Simulation teacher","Single policy","Routed policy"]
    desc=["Training placement","Matched autonomous test","Matched autonomous test"]
    width=320;gap=12;pad=20;canvas=3*width+2*gap+2*pad
    final=max(s["time"][-1] for s in sources)
    for j,t in enumerate(np.arange(0,final+1.,1/6)):
        im=Image.new("RGB",(canvas,510),"#172226");draw=ImageDraw.Draw(im)
        draw.text((pad,14),"Round-shouldered bottle  /  near-full target",font=font(22,True),fill="white")
        for i,s in enumerate(sources):
            x=pad+i*(width+gap)
            draw.text((x,58),headers[i],font=font(18,True),fill="#b3e8dc" if i==0 else "#e5e4f4")
            draw.text((x,84),desc[i],font=font(13),fill="#bfc8cb")
            k=max(0,int(np.searchsorted(s["time"],t,side="right"))-1)
            with Image.open(io.BytesIO(s["images"][k].tobytes())) as frame:
                im.paste(frame.resize((width,width),Image.Resampling.LANCZOS),(x,109))
            row=s["samples"][k]
            delivered=max(0.,row["cup_ml"]-s["spec"]["cup_initial_ml"])
            state="Grasp verified" if row["grasp_verified"] else "No verified grasp"
            if t>=s["time"][-1]:state="Ended · "+state.lower()
            draw.text((x,439),state,font=font(15,True),fill="white")
            draw.text((x,464),f"Transferred {delivered:.1f} mL  ·  Level {100*row['cup_fill_fraction']:.0f}%",font=font(13),fill="#c7d1d4")
        draw.text((pad,488),f"Isaac Sim    /    {min(t,final):04.1f} s    /    2× playback",font=font(11),fill="#aebabe")
        im.save(output/f"{j:04d}.jpg",quality=90)
    for f in files:f.close()


if __name__=="__main__":main()
