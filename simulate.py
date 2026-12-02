"""Ground-plane target tracking with a mobile pan/tilt camera. SI units."""
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from camera import Camera, segment_box

OUT = Path(__file__).resolve().parent / "results"
DT, STEPS, HEIGHT = 0.2, 156, 2.4
VMAX = 1.6
SLEW = np.deg2rad([60., 35.])
BOX = (np.array([-1.4, -0.8, 0.]), np.array([1.4, 1.2, 3.]))
ACTIONS = np.array([[0., 0.]] + [[VMAX*np.cos(a), VMAX*np.sin(a)]
                                  for a in np.arange(8)*np.pi/4])
POLICIES = ("scan", "gimbal", "mobile")
CASES = ("clear", "box", "turn")
FIELDS = ("time","true_x","true_y","est_x","est_y","robot_x","robot_y",
          "pan","tilt","visible","u","v","position_error","sigma_xy")


def camera_at(base, angles):
    return Camera(position=(*base, HEIGHT), pan=angles[0], tilt=angles[1])


def aim(base, point):
    dx, dy = point-base
    return np.array([np.arctan2(dx, -dy), np.pi/2+np.arctan2(HEIGHT,np.hypot(dx,dy))])


def slew(angles, desired, duration):
    delta = (desired-angles+np.pi) % (2*np.pi)-np.pi
    return angles+np.clip(delta, -SLEW*duration, SLEW*duration)


def admissible(start, end, boxes):
    if np.any(np.abs(end)>[15,9]):
        return False
    for lo, hi in boxes:
        margin = np.array([0.35,0.35,0.])
        if segment_box([*start,0.5],[*end,0.5],lo-margin,hi+margin):
            return False
    return True


def choose_velocity(base, angles, estimate, boxes):
    # Piecewise constant candidate velocities; estimate extrapolated at three horizons.
    costs = np.zeros(len(ACTIONS))
    for h in (0.6,1.2,1.8):
        future = estimate[:2]+h*estimate[2:]
        for i, velocity in enumerate(ACTIONS):
            if not np.isfinite(costs[i]):
                continue
            endpoint = base+h*velocity
            if not admissible(base,endpoint,boxes):
                costs[i] = np.inf
                continue
            orientation = slew(angles,aim(endpoint,future),h)
            cam = camera_at(endpoint,orientation)
            uv,visible = cam.measure([[*future,0]], boxes)
            distance = np.linalg.norm(endpoint-future)
            centered = np.sum((uv[0]/[cam.width/2,cam.height/2])**2) if visible[0] else 0.
            costs[i] += 12*(not visible[0])+0.15*(distance-4)**2+centered+0.03*(velocity@velocity)
    return ACTIONS[np.argmin(costs)]


def run(case, policy, seed, sigma=0.0002):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(STEPS,2))*sigma
    boxes = [] if case=="clear" else [BOX]
    base = np.array([-9.,-3.5])
    angles = aim(base,np.array([-9.,3.]))  # prior search direction shared by all policies
    x = np.array([-9.25,3.25,0.,0.])
    P = np.diag([1.,1.,1.,1.])
    F = np.eye(4)
    F[:2,2:] = DT*np.eye(2)
    G = np.vstack([0.5*DT**2*np.eye(2),DT*np.eye(2)])
    Q = 0.8**2*(G@G.T)
    R = sigma**2*np.eye(2)
    rows = []
    for k in range(STEPS):
        t = k*DT
        truth = np.array([-9.+0.57*t,3.+(1.3*np.sin(0.38*t) if case=="turn" else 0.)])
        cam = camera_at(base,angles)
        uv,vis = cam.measure([[*truth,0.]],boxes)
        z = uv[0]+noise[k]
        if vis[0]:
            projection,_ = cam.project([[*x[:2],0.]])
            jac = cam.projection_jacobian([[*x[:2],0.]])[0,:,:2]
            if np.isfinite(jac).all():
                H = np.column_stack([jac,np.zeros((2,2))])
                K = np.linalg.solve(H@P@H.T+R,H@P).T
                x += K@(z-projection[0])
                A = np.eye(4)-K@H
                P = A@P@A.T+K@R@K.T
        rows.append([t,*truth,*x[:2],*base,*angles,int(vis[0]),*z,
                     np.linalg.norm(x[:2]-truth),np.sqrt(np.trace(P[:2,:2]))])
        xnext = F@x
        if policy=="mobile":
            base = base+DT*choose_velocity(base,angles,x,boxes)
        desired = aim(base,xnext[:2])
        if policy=="scan":
            # Same initial aim, periodic pan/tilt without measurement feedback.
            desired = aim(base,np.array([-9.,3.]))+np.deg2rad(
                [35*np.sin(2*np.pi*(t+DT)/12),8*np.sin(2*np.pi*(t+DT)/12)])
        angles = slew(angles,desired,DT)
        x,P = xnext,F@P@F.T+Q
    return np.asarray(rows)


def metrics(rows):
    visible = rows[:,9].astype(bool)
    gaps = [len(list(g)) for value,g in itertools.groupby(visible) if not value]
    return [visible.mean(),max(gaps,default=0)*DT,np.sqrt(np.mean(rows[:,12]**2)),
            np.linalg.norm(np.diff(rows[:,5:7],axis=0),axis=1).sum()]


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/"trials.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","policy","seed","visible_fraction","max_gap_s","rmse_m","travel_m"])
        for case,policy,seed in itertools.product(CASES,POLICIES,range(8)):
            rows = run(case,policy,seed)
            writer.writerow([case,policy,seed,*metrics(rows)])
            if seed==0:
                np.savetxt(OUT/f"{case}_{policy}.csv",rows,delimiter=",",fmt="%.8g",
                           header=",".join(FIELDS),comments="")


if __name__=="__main__":
    main()
