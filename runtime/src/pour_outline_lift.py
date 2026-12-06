"""Fit a known upright bottle profile to RGB edges in the calibrated task camera."""
import io

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter


def edge_cost(encoded):
    with Image.open(io.BytesIO(bytes(encoded))) as image:
        gray = gaussian_filter(np.asarray(image.convert("L"), dtype=float), .7)
    gy, gx = np.gradient(gray)
    strength = np.hypot(gx, gy)
    edges = (strength > 4.) & (strength >= .82 * maximum_filter(strength, 3))
    return np.minimum(distance_transform_edt(~edges), 8.)


def landmarks(profile, camera, center):
    """Rim, widest rings and side contours. Ignore the gripper at the waist."""
    rings = np.asarray(profile)
    z, radius = rings.T
    radius = radius + .0024
    azimuth = np.arctan2(*(camera[:2]-center[:2])[::-1])
    angles = np.linspace(0, 2*np.pi, 24, endpoint=False)
    points = []
    for i in [len(z)-1, *np.flatnonzero((radius[1:-1]>radius[:-2]) &
                                         (radius[1:-1]>radius[2:]))+1]:
        points.extend(np.c_[radius[i]*np.cos(angles), radius[i]*np.sin(angles),
                            np.full(len(angles),z[i])])
    for az in (azimuth-np.pi/2, azimuth+np.pi/2):
        heights = np.linspace(z[0],z[-1],32)
        widths = np.interp(heights,z,radius)
        points.extend(np.c_[widths*np.cos(az),widths*np.sin(az),heights])
    return np.array(points)


def fit_outline(cost, cal, profile, center, offsets):
    T, K = np.asarray(cal["T"]), np.asarray(cal["K"])
    offsets = np.asarray(offsets)
    shape = landmarks(profile, T[:3,3], center)
    camera = (np.asarray(center)+offsets[:,None,:]+shape-T[:3,3]) @ T[:3,:3]
    u = np.rint(K[0,2]-K[0,0]*camera[:,:,0]/camera[:,:,2]).astype(int)
    v = np.rint(K[1,2]+K[1,1]*camera[:,:,1]/camera[:,:,2]).astype(int)
    h,w = cost.shape
    visible = (u>=0)&(u<w)&(v>=0)&(v<h)
    distances = np.where(visible,cost[v.clip(0,h-1),u.clip(0,w-1)],8.)
    scores = np.exp(-.5*(distances/1.8)**2).mean(axis=1)
    index = int(np.argmax(scores))
    return center+offsets[index], float(scores[index])


def grid(xy, heights):
    return np.array(np.meshgrid(xy,xy,heights,indexing="ij")).reshape(3,-1).T


def initial_pose(cost, cal, profile, neck_base):
    rough,_ = fit_outline(cost,cal,profile,neck_base,grid(np.arange(-.055,.056,.005),[0.]))
    return fit_outline(cost,cal,profile,rough,grid(np.arange(-.005,.006,.001),[0.]))


def verified_pose(cost, cal, profile, neck_base):
    base, score = initial_pose(cost, cal, profile, neck_base)
    if score < .70:
        # A stable neck heatmap can lock onto another edge of a curved bottle.
        rough, _ = fit_outline(cost, cal, profile, neck_base,
                               grid(np.arange(-.150, .151, .006), [0.]))
        wide_base, wide_score = fit_outline(cost, cal, profile, rough,
                                            grid(np.arange(-.006, .0061, .001), [0.]))
        if wide_score > score:
            base, score = wide_base, wide_score
    return base, score


def lift_evidence(cost, cal, profile, base, travel):
    candidate = base + travel
    near = grid(np.arange(-.010,.011,.005),[-.004,0.,.004])
    lifted, score = fit_outline(cost,cal,profile,candidate,near)
    _, stationary = fit_outline(cost,cal,profile,base,near)
    return lifted,score,stationary
