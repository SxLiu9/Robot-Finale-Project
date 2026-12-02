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
    print("72 trials verified; camera velocity derivative max residual (m/s):",derivative_check())


if __name__=="__main__":
    main()
