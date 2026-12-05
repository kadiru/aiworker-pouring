"""Export the two simultaneous camera windows, with observation-time cup gain."""
import io
import sys

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from score_viewpair import CAMS, DEST, HOST, read
from pour_guard_vision import project


def render(label):
    folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json")]
    spec=read(folder/"parameters.json")
    decisions=read(folder/"policy-decisions.json")
    fresh=label.startswith("viewpair-fresh-")
    start=next(i for i,row in enumerate(decisions) if "rim_xy" in row)
    brake_row=next((row for row in decisions if row.get("stop_latched") is not None),None)
    brake=brake_row["t"] if brake_row else None
    brake_reason=brake_row["stop_latched"] if brake_row else ""
    estimates={}
    if not fresh:
        with np.load(DEST/(label+"-crops.npz")) as data:
            for cam in CAMS:
                estimates[cam]=data["gain_"+cam]
            assert abs(data["time"][0]-decisions[start]["t"])<.0001
    with h5py.File(folder/"episode.hdf5") as h:
        d=h["data/demo_0"]; ts=d["time"][:]
        center=np.array(decisions[start]["rim_xy"])
        gt=d["ground_truth/cup_ml"][:]
        gains=np.r_[0.,gt[:-1]-gt[0]]
        select=np.flatnonzero(gains>=6.)
        poster=int(select[0]) if len(select) else int(gains.argmax())
        windows=[]
        for cam in CAMS:
            K=h["calibration/"+cam+"/intrinsics"][:]
            T=d["obs/"+cam+"_world_T_camera"][start]
            uv=project(np.r_[center,1.04+spec["declared_cup_geometry"]["rim_z_m"]],dict(K=K,T=T))
            x,y=np.rint(uv).astype(int)
            windows.append((x-220,y-286,x+220,y+154))
        fonts="/usr/share/fonts/truetype/dejavu/DejaVuSans"
        small=ImageFont.truetype(fonts+".ttf",18)
        large=ImageFont.truetype(fonts+"-Bold.ttf",25)
        title={"double_curve_06":"Double-curved 06","hourglass":"Hourglass"}[spec["bottle_shape"]]
        for i in sorted(set(range(0,len(ts),2)) | {poster}):
            frame=Image.new("RGB",(904,582),"#f7f8f4"); dr=ImageDraw.Draw(frame)
            dr.text((12,6),title,font=large,fill="#173330")
            dr.text((410,10),f"Isaac Sim   |   {ts[i]:.2f} s   |   Actual cup gain  {gains[i]:.2f} mL",font=small,fill="#203735")
            for col,(cam,box) in enumerate(zip(CAMS,windows)):
                x=8+col*448; nm=("Original view","Opposite view")[col]
                j=i-start
                value=""
                if cam in estimates and 0<=j<len(estimates[cam]):
                    value=f"  ·  estimate {estimates[cam][j]:.2f} mL"
                dr.text((x,55),nm+value,font=small,fill="#123d38")
                with Image.open(io.BytesIO(bytes(d["obs/"+cam+"_image"][i]))) as photo:
                    frame.paste(photo.crop(box),(x,86))
            status=("Braking on "+brake_reason.replace("_"," ")
                    if brake is not None and ts[i]>=brake-.0001 else str(decisions[i]["mode"]).replace("_"," ").capitalize())
            if fresh:
                value=decisions[i].get("gain_ml")
                detail="Two-view gain estimate" + (f"  {value:.2f} mL" if value is not None else "  —")
                dr.text((12,542),status,font=small,fill="#173330")
            else:
                detail="Opposite camera: recording only"
                dr.text((12,542),"Original controller: "+status,font=small,fill="#173330")
            dr.text((555,542),detail,font=small,fill="#173330")
            if i==poster:frame.save(DEST/(label+".webp"),lossless=True)
            if i%2==0:
                frame.save(sys.stdout.buffer,format="JPEG",quality=90)


if __name__=="__main__":
    render(sys.argv[1])
