"""Create private diagnostic figures from previously verified E3 reports."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cloud.storage import put_once
from .diagnostics import volume_band
from .reference import read_private


def diagnostics_points(client,bucket,campaign):
    table = defaultdict(list)
    for index in range(45):
        receipt,_ = read_private(client,bucket,f"{campaign}/verified/patient-{index:02}.json")
        for pair in receipt["report"]["pairs"]:
            for person in pair["diagnostics"]:
                group=person["reference_group"]
                band=volume_band(person["volume_mm3"])
                for r in person["conditions"]:
                    target=r.get("target",{})
                    source=r.get("input",{})
                    if source.get("dice") is None or target.get("dice") is None:
                        continue
                    point=(source["dice"],target["dice"],r["controlled_gain"],source["centroid_error_mm"],
                           band,r["condition"])
                    table[group].append(point)
    return table


def render(points,directory):
    colors={"U2-control":"#444966","U3":"#00738a","U4":"#a64127","U5":"#588334"}
    for group, rows in points.items():
        fig,axes=plt.subplots(2,2,figsize=(9,7),layout="constrained")
        for tag,color in colors.items():
            selected=[(x,y,g,p,band) for x,y,g,p,band,condition in rows if condition==tag]
            a=np.asarray([[x,y,g] for x,y,g,_p,_band in selected])
            if not len(a):
                continue
            axes[0,0].scatter(a[:,0],a[:,1],s=18,alpha=.7,c=color,label=tag)
            axes[0,1].scatter(a[:,0],a[:,2],s=18,alpha=.7,c=color)
            axial=[(p,g) for _x,_y,g,p,_band in selected if p is not None]
            if axial:
                x,y=np.asarray(axial).T
                axes[1,0].scatter(x,y,s=18,alpha=.7,c=color)
            for j,band in enumerate(("lt100","100_to_lt1000","ge1000")):
                deltas=[g for _x,_y,g,_p,v in selected if v==band]
                if deltas:
                    axes[1,1].scatter(j + .12*(list(colors).index(tag)-1.5),np.mean(deltas),
                                     s=20+5*len(deltas),color=color)
        axes[0,0].plot([0,1],[0,1],ls="--",color="gray",lw=1)
        axes[0,0].legend(frameon=False)
        labels=(("Native input prompt Dice","Native output Dice"),
                ("Native input prompt Dice","Controlled gain"),
                ("Input centroid error (mm)","Controlled gain"),
                ("Current target volume (mm³)","Mean controlled gain"))
        for point,(x,y) in zip(axes.flat,labels):
            point.set(xlabel=x,ylabel=y)
            if point is not axes[0,0]:
                point.axhline(0,ls="--",color="gray",lw=1)
        axes[1,1].set_xticks(range(3),["<100","100–<1,000","≥1,000"])
        fig.suptitle(f"Prompt quality and refinement, {group.replace('_',' ')}")
        fig.savefig(directory/f"prompt-refinement-{group}.png",dpi=180)
        plt.close(fig)


def archive(client,bucket,campaign):
    points=diagnostics_points(client,bucket,campaign)
    with TemporaryDirectory(prefix="decision-figures-") as folder:
        directory=Path(folder)
        render(points,directory)
        return [put_once(client,bucket,f"{campaign}/reports/{image.name}",image) for image in sorted(directory.iterdir())]
