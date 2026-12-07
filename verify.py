"""Check the coupled robot-camera derivative and archived run invariants."""
import csv
import numpy as np
from simulate import (OUT, CASES, POLICIES, BOX, DT, HEIGHT, SLEW, VMAX,
                      admissible, camera_at, metrics, run)


def derivative_check():
    base = np.array([-2., -4.])
    angles = np.array([2.7, 2.])
    X = np.array([0., 2., 0.])
    w = np.array([0.15,-0.12])
    vc, vt = np.array([0.4,-0.15]), np.array([0.6,0.2,0.])
    cam = camera_at(base,angles)
    R = cam.rotation()
    q = R.T@(X-np.array([*base,HEIGHT]))
    axis = np.array([np.cos(angles[0]),np.sin(angles[0]),0.])
    omega = R.T@(w[0]*np.array([0.,0.,1.])+w[1]*axis)
    qdot = R.T@(vt-np.array([*vc,0.]))-np.cross(omega,q)
    expected = (cam.projection_jacobian([X])[0]@R)@qdot
    def uv(t):
        return camera_at(base+t*vc,angles+t*w).project([X+t*vt])[0][0]
    actual = (uv(1e-5)-uv(-1e-5))/2e-5
    err = np.max(abs(actual-expected))
    assert err < 1e-10
    return err


def main():
    with (OUT/"trials.csv").open() as f:
        trials=list(csv.DictReader(f))
    assert len(trials)==len(CASES)*len(POLICIES)*8
    for record in trials:
        case,p,seed=record["case"],record["policy"],int(record["seed"])
        a=run(case,p,seed)
        if seed==0:
            stored=np.loadtxt(OUT/f"{case}_{p}.csv",delimiter=",",skiprows=1)
            assert np.allclose(a,stored,atol=1e-7,equal_nan=True)
        vel=np.diff(a[:,5:7],axis=0)/DT
        assert np.linalg.norm(vel,axis=1).max() <= VMAX+1e-8
        assert (np.abs(np.diff(a[:,7:9],axis=0))<=DT*SLEW+1e-8).all()
        assert all(admissible(u,v,[] if case=="clear" else [BOX]) for u,v in zip(a[:-1,5:7],a[1:,5:7]))
        assert np.array_equal(np.isfinite(a[:,10]),a[:,9].astype(bool))
        assert np.isfinite(a[:,12:]).all()
        assert np.allclose(metrics(a),[float(record[k]) for k in ("visible_fraction","max_gap_s","rmse_m","travel_m")])
    reported_numbers(trials)
    print("72 trials verified; camera velocity derivative max residual (m/s):",derivative_check())


def reported_numbers(trials):
    """Keep the rounded statistics in main.tex tied to the archived trials."""
    import math
    groups = {}
    for record in trials:
        groups.setdefault((record["case"], record["policy"]), []).append(record)
    def col(case, policy, key):
        return [float(row[key]) for row in groups[(case, policy)]]
    expected = {
        ("clear","scan"): (0.436, 8.4, 0.910, 0.305, 0.0),
        ("clear","gimbal"): (1.0, 0.0, 0.302, 0.036, 0.0),
        ("clear","mobile"): (1.0, 0.0, 0.080, 0.008, 22.2),
        ("box","scan"): (0.314, 19.2, 1.740, 0.780, 0.0),
        ("box","gimbal"): (0.596, 12.6, 1.476, 0.878, 0.0),
        ("box","mobile"): (1.0, 0.0, 0.079, 0.009, 23.8),
        ("turn","scan"): (0.410, 9.4, 3.329, 1.265, 0.0),
        ("turn","gimbal"): (0.699, 9.4, 1.129, 0.529, 0.0),
        ("turn","mobile"): (1.0, 0.0, 0.079, 0.009, 24.6),
    }
    for key,(vis,gap,rmse,sd,travel) in expected.items():
        case,policy=key
        got_vis=sum(col(case,policy,"visible_fraction"))/8
        got_gap=sum(col(case,policy,"max_gap_s"))/8
        errs=col(case,policy,"rmse_m")
        got_rmse=sum(errs)/8
        got_sd=math.sqrt(sum((e-got_rmse)**2 for e in errs)/7)
        got_travel=sum(col(case,policy,"travel_m"))/8
        assert abs(got_vis-vis)<0.0015, (key, got_vis)
        assert abs(got_gap-gap)<0.05, (key, got_gap)
        assert abs(got_rmse-rmse)<0.0006, (key, got_rmse)
        assert abs(got_sd-sd)<0.0006, (key, got_sd)
        assert abs(got_travel-travel)<0.05, (key, got_travel)
    turn_g=col("turn","gimbal","rmse_m")
    turn_m=col("turn","mobile","rmse_m")
    diff=[a-b for a,b in zip(turn_g,turn_m)]
    mean=sum(diff)/8
    sd=math.sqrt(sum((d-mean)**2 for d in diff)/7)
    assert abs(mean-1.050)<0.001
    assert abs(sd-0.525)<0.001
    assert all(b<a for a,b in zip(turn_g,turn_m))
    rows=np.loadtxt(OUT/"turn_gimbal.csv", delimiter=",", skiprows=1)
    visible=rows[:,9].astype(bool)
    assert abs(np.sum(rows[~visible,12]**2)/np.sum(rows[:,12]**2)-0.981)<0.002
    scan=np.loadtxt(OUT/"clear_scan.csv", delimiter=",", skiprows=1)
    behind=front=0
    for row in scan:
        if row[9]>0.5:
            continue
        cam=camera_at(row[5:7], row[7:9])
        q=(np.array([row[1],row[2],0.])-np.array([*row[5:7], HEIGHT]))@cam.rotation()
        if q[2]<=1e-10:
            behind+=1
        else:
            front+=1
    assert (behind, front)==(14, 74)
    assert f"{derivative_check():.2e}"=="4.01e-13"


if __name__=="__main__":
    main()
