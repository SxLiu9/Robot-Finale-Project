"""Emit editable LaTeX and a paginated PDF from the same report and trial data."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from xml.sax.saxutils import escape
from verify import derivative_check

ROOT = Path(__file__).resolve().parent
groups = defaultdict(list)
with (ROOT/"results/trials.csv").open() as stream:
    for row in csv.DictReader(stream):
        groups[row["case"],row["policy"]].append([float(row[key]) for key in
            ("visible_fraction","max_gap_s","rmse_m","travel_m")])
stats = {key:np.mean(vals,axis=0) for key,vals in groups.items()}
table = [["Scenario","Policy","Visible","Gap (s)","RMSE (m)","Travel (m)"]]
for (case,policy),(v,g,e,d) in stats.items():
    table.append([case,policy,f"{100*v:.1f}%",f"{g:.1f}",f"{e:.3f}",f"{d:.1f}"])
mobile=stats["turn","mobile"]
fixed=stats["turn","gimbal"]
abs_text=(f"An opaque obstacle creates two ways to lose a target: the image can move beyond the sensor boundary, or the obstacle can interrupt the sight line. A planar mobile robot uses noisy image positions to estimate a ground target and select a new camera viewpoint. Across eight paired noise realizations in the turning scenario, mobile tracking maintained observations at {100*mobile[0]:.1f}% of samples with {mobile[2]:.3f} m mean position RMSE. A stationary feedback gimbal observed {100*fixed[0]:.1f}% with {fixed[2]:.3f} m RMSE. The mobile policy traveled {mobile[3]:.1f} m on average. These results characterize a simulated point target, known geometry and a coarse set of admissible base velocities.")
# One title page followed by five body pages and references.
sections=[
("Introduction and robot model",[
("p","A camera can follow a target with its optical axis while losing the line of sight behind a wall. This project asks whether translating the camera, in addition to rotating it, reduces tracking error when the target passes a box. The midterm project [1] established the projection, field of view and visibility test. The final project couples that sensor to a moving platform, an estimator and a viewpoint controller, addressing the tracking objective in the assignment [2]."),
("h","State and feasible motion"),
("p","A holonomic ground base carries a camera at a fixed height of 2.4 m. The horizontal position b has two components. The gimbal angles are pan and tilt. A world-aligned base frame is assumed, with independent planar translation; wheel dynamics and slip are outside this model. Each command is held for 0.2 s. The base can stop or translate at 1.6 m/s along one of eight compass directions. Pan and tilt slew at up to 60 and 35 degrees/s respectively."),
("eq",("b(k+1) = b(k) + dt u(k)",r"b_{k+1}=b_k+\Delta t\,u_k")),
("p","The base center stays in the rectangle |x| <= 15 m, |y| <= 9 m. Segment intersection against the obstacle expanded by 0.35 m in x and y enforces footprint clearance. The physical obstacle occupies x from -1.4 to 1.4 m, y from -0.8 to 1.2 m and z from 0 to 3 m. Thus the same object restricts reachable robot positions and can remove an observation from the filter."),
("h","Target and available information"),
("p","The target is a point on the known horizontal ground plane. The simulator knows its trajectory. The filter starts with a coarse position prior and zero velocity, then consumes image measurements and known camera poses. The controller receives the estimated state and the obstacle map. True positions are used in the sensor simulator and in evaluation. This separation permits an error measurement during periods when the target is invisible.")
]),
("Measurement and sensitivity",[
("p","Let C be the camera center, X a world target, and R the camera-to-world rotation. Pan rotates about world z; tilt rotates about the intermediate x axis. The optical axis is camera z. The positive-depth pinhole model uses focal length 20 mm and a 36 by 24 mm image plane. Image positions are physical lengths."),
("eq",("R = Rz(pan) Rx(tilt),    q = R^T (X - C)",r"R=R_z(\psi)R_x(\phi),\quad q=R^T(X-C)")),
("eq",("h(q) = f (qx/qz, qy/qz)",r"h(q)=f(q_x/q_z,\ q_y/q_z)^T")),
("p","Availability requires positive depth, |h_x| <= 18 mm, |h_y| <= 12 mm and an unobstructed segment from C to X. A grazing intersection with the closed box blocks the ray. An available observation adds independent zero-mean Gaussian noise with standard deviation 0.2 mm on each image coordinate. Missing observations produce a prediction-only filter step."),
("h","How motion affects the measurement"),
("p","Differentiate q in the moving camera frame. With camera angular velocity w expressed in camera coordinates, the first term below represents relative translation and the second represents rotation. The two rows of the projection derivative map that relative motion to image velocity."),
("eq",("dq/dt = R^T (v_target - v_camera) - w x q",r"\dot q=R^T(v_X-v_C)-\omega_C\times q")),
("eq",("dh_i/dt = f (qz dq_i/dt - q_i dqz/dt) / qz^2,  i = x,y",r"\dot h_i=f(q_z\dot q_i-q_i\dot q_z)/q_z^2,\quad i\in\{x,y\}")),
("p",f"The world angular velocity is the sum of pan rate times world z and tilt rate times the pan-rotated x axis. Multiplying by the transpose of R converts it to camera coordinates. A centered time difference with step 0.00001 s, simultaneously moving the target, translating the base and slewing both axes, agrees with the analytic image velocity to {derivative_check():.2e} m/s in the tested pose."),
("p","At fixed orientation and depth, transverse image displacement scales as f/qz. Greater depth can therefore amplify position uncertainty for a given image error. Pure pan/tilt can move an image into the FOV, but at a fixed center it leaves the physical segment from C to X unchanged. A translating base can change both quantities. The visibility gate must be checked geometrically at occlusion and image boundaries.")
]),
("Estimator and control",[
("h","Prediction and update"),
("p","The extended Kalman filter estimates planar position and velocity in the order x, y, vx, vy [3]. It propagates a constant-velocity state between images. Process noise assumes independent per-step acceleration with standard deviation 0.8 m/s squared. Initial position is (-9.25, 3.25) m; velocity is zero. Each initial component has variance one in its corresponding squared units."),
("eq",("x- = F x,    P- = F P F^T + G Qa G^T",r"\hat x^-=F\hat x,\quad P^-=FPF^T+GQ_aG^T")),
("p","The diagonal blocks of F are identity; its upper right block is dt times identity and its lower left block is zero. The blocks of G are dt squared over two and dt, each times identity. The image Jacobian H contains the first two world-position columns of the midterm projection Jacobian and zero instantaneous velocity columns. Velocity becomes observable through successive position updates when geometry permits. The filter computes the innovation against predicted image position and uses the Joseph covariance update. During missed frames its covariance propagates with process noise."),
("h","Short-horizon viewpoint selection"),
("p","At each sample the mobile controller extrapolates the current target estimate to 0.6, 1.2 and 1.8 s. It tests nine constant base velocities, rejects paths crossing the inflated obstacle or workspace boundary, and predicts the slew-limited camera orientation toward each forecast position. Across the three horizons it sums the score below, then executes only the first 0.2 s of the lowest-scoring action."),
("eq",("cost = 12 miss + 0.15 (range - 4)^2 + center + 0.03 speed^2",r"\ell=12\,m+0.15(d-4)^2+c+0.03\|u\|^2")),
("p","The binary term m flags predicted missing observations. Horizontal distance d uses metres. The centering term c is the sum of squared horizontal and vertical image offsets normalized by their respective half-image dimensions; c is zero for missing observations. The 4 m preferred range balances proximity and standoff. The weights are design choices. A short horizon, point prediction and discrete actions limit optimality to this candidate comparison."),
("p","After the base action, the gimbal turns toward the one-step target prediction within the slew limits. Applying the actual sensor gate at the next sampling instant closes the loop. Both feedback policies share this estimator and gimbal rule.")
]),
("Experiments and quantitative results",[
("p","There are 156 samples from 0 to 31 s. All three scenarios use target x = -9 + 0.57t m. Clear uses y = 3 m and no box. Box adds the opaque obstacle with identical target motion. Turn retains the box and uses y = 3 + 1.3 sin(0.38t) m, introducing acceleration that the filter must accommodate. The robot begins at (-9, -3.5) m with a common nominal aim point. Seeds 0 through 7 supply eight paired image-noise sequences per scenario. Noise is generated even for discarded frames so time alignment is preserved."),
("p","Scan keeps the base fixed and prescribes a 12 s pan/tilt cycle with amplitudes 35 and 8 degrees. Gimbal keeps the base fixed and aims using feedback. Mobile adds the base planner. All receive identical initial priors and motion limits. Comparing scan with gimbal isolates feedback aiming; comparing gimbal with mobile measures the effect of allowing translation with this planner."),
("table",table),
("p","Table 1. Means over eight trials per row. Visible is the fraction of all samples with a measurement. Gap is the largest count of consecutive missing samples times dt. RMSE is the square root of mean squared horizontal position error across all samples in each trial, then averaged over seeds. Travel is the sum of executed horizontal step lengths."),
("p",f"In clear space feedback aiming retained every observation even at the fixed base. Adding the box to that same straight path reduced the fixed-gimbal availability to {100*stats['box','gimbal'][0]:.1f}%. In the turning case the mean RMSE reduction from allowing mobile control was {100*(1-mobile[2]/fixed[2]):.1f}%. Across the eight turning trials, the sample standard deviations of per-trial RMSE were {np.std(np.array(groups['turn','gimbal'])[:,2],ddof=1):.3f} m for gimbal and {np.std(np.array(groups['turn','mobile'])[:,2],ddof=1):.3f} m for mobile. Noise replicates probe estimator variation within these particular geometries.")
]),
("Tracking behavior and conclusions",[
("image",("results/scene.png","Figure 1. Turning trial, seed 0, at 20.4 s. All panels share world coordinates. The small green tick shows camera heading; the blue cross shows estimated position.")),
("image",("results/errors.png","Figure 2. Error over the full turning trial for the same seed. Missing observations are included. The accompanying GIF replays this trial with observation status and instantaneous error.")),
("p","Figure 1 shows the geometric advantage of placing the camera on the target side of the obstacle. A stationary camera can point at the predicted location and still lack a clear sight line. Gaps then leave a constant-velocity estimate extrapolating through a curved trajectory. Figure 2 links these periods to ground-position error. The gimbal-only comparison shows that translating the base adds value beyond simply centering the target."),
("p","The result depends on a known flat ground plane, accurate robot pose, a known static box, a single correctly associated point and bounded target motion. Real detection failures, drive acceleration and map uncertainty would change visibility and filter behavior. Within the tested conditions, translation preserved observations and reduced error, at the measured cost of base travel.")
]),
("References",[
("p","[1] SxLiu9. PT Camera: ECE 5240 Midterm Project. Simulation, technical report and pinhole measurement implementation. github.com/SxLiu9/MidtermProject."),
("p","[2] Cornell University. Robot Perception, Final Project, 2026. Assignment specifications, graduate-level analysis requirements and report guidelines."),
("p","[3] G. Welch and G. Bishop. An Introduction to the Kalman Filter. University of North Carolina at Chapel Hill, Department of Computer Science, Technical Report TR 95-041, 1995.")
])]

def tex(s):
    return s.replace("&",r"\&").replace("%",r"\%").replace("_",r"\_").replace("<=",r"$\leq$").replace("|",r"$\vert$")


def render():
    title="Active visual tracking with a mobile pan/tilt camera"
    pdf=Canvas(str(ROOT/"report.pdf"),pagesize=(612,792),invariant=1)
    pdf.setTitle(title)
    lines=[r"\documentclass[11pt]{article}",r"\usepackage[margin=1in]{geometry}",
           r"\usepackage{amsmath,graphicx,booktabs}",r"\setlength{\parskip}{5pt}",
           r"\setlength{\parindent}{0pt}",r"\begin{document}",r"\begin{titlepage}",
           r"\vspace*{1.3in}{\Large ECE 5240 $\cdot$ Robot Perception}\par\bigskip",
           r"{\Huge "+title+r"}\par\bigskip","Individual report draft "+r"\par",
           "% Add your name here after personal review.",r"\vfill\section*{Abstract}",tex(abs_text),r"\end{titlepage}"]
    dark="#203448"
    def paragraph(content,y,size=11.3,lead=16.5,bold=False):
        style=ParagraphStyle("text",fontName="Helvetica-Bold" if bold else "Helvetica",
                              fontSize=size,leading=lead,textColor=colors.HexColor(dark))
        obj=Paragraph(escape(content),style)
        _,h=obj.wrap(500,700)
        obj.drawOn(pdf,56,y-h)
        return y-h-10
    def page_header(title,page):
        pdf.setFillColor(colors.HexColor("#127e72"))
        pdf.setFont("Helvetica-Bold",10)
        pdf.drawString(56,745,"ECE 5240    /    ROBOT PERCEPTION")
        pdf.setStrokeColor(colors.HexColor("#b0c8c4"))
        pdf.line(56,729,556,729)
        pdf.setFont("Helvetica",9)
        pdf.drawRightString(556,37,f"Individual report draft     /     {page}")
        return paragraph(title,708,24,28,True)-8
    page_header("Active visual tracking",1)
    paragraph("with a mobile pan/tilt camera",659,24,29)
    paragraph("Individual report draft   /   December 2026",590,13,19)
    paragraph("Abstract",440,16,20,True)
    paragraph(abs_text,405,12.3,19)
    pdf.showPage()
    for page,(title,blocks) in enumerate(sections,2):
        y=page_header(title,page)
        lines.append(r"\section*{"+tex(title)+"}")
        for kind,body in blocks:
            if kind in ("p","h"):
                lines.append((r"\subsection*{"+tex(body)+"}") if kind=="h" else tex(body)+"\n")
                y=paragraph(body,y,13 if kind=="h" else 10.6,17 if kind=="h" else 15.3,kind=="h")
            elif kind=="eq":
                plain,math=body
                y=paragraph(plain,y,11.3,16,True)
                lines.append(r"\["+math+r"\]")
            elif kind=="image":
                path,caption=body
                img=ImageReader(str(ROOT/path))
                w,h=img.getSize()
                height=480*h/w
                pdf.drawImage(img,66,y-height,width=480,height=height)
                y=paragraph(caption,y-height-4,9,12)-2
                lines.extend([r"\includegraphics[width=0.94\linewidth]{"+path+"}",r"{\small "+tex(caption)+r"\par}"])
            elif kind=="table":
                lines.append(r"\begin{center}\begin{tabular}{llrrrr}\toprule")
                for j,row in enumerate(body):
                    lines.append(" & ".join(tex(s) for s in row)+r" \\")
                    if j==0:
                        lines.append(r"\midrule")
                    pdf.setFillColor(colors.HexColor("#e2eeec" if j==0 else ("#f0f4f5" if j%2 else "#ffffff")))
                    pdf.rect(56,y-16,500,16,fill=1,stroke=0)
                    pdf.setFillColor(colors.HexColor(dark))
                    pdf.setFont("Helvetica-Bold" if j==0 else "Helvetica",9.5)
                    for x,s in zip((62,146,228,301,383,473),row):
                        pdf.drawString(x,y-11,s)
                    y-=16
                lines.append(r"\bottomrule\end{tabular}\end{center}")
                y-=9
        if y<42:
            raise RuntimeError(f"Page {page} overflow: {y}")
        pdf.showPage()
        lines.append(r"\clearpage")
    pdf.save()
    (ROOT/"report.tex").write_text("\n".join(lines+[r"\end{document}",""]))


if __name__=="__main__":
    render()
