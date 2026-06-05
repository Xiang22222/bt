#!/usr/bin/env python3
"""
Generate biomechanical stick figure PDFs using proper FK from gait3d_pelvis213.

This script:
1. Compiles gait3d_pelvis213_FK_al.c into a shared library using gcc
2. Parses gait3d_pelvis213.osim XML to extract joint geometry parameters,
   fitting 4th-degree polynomials to the knee SimmSpline data
3. Loads joint trajectory data from runningJoints_*.mat files
4. Computes FK for 7 equally-spaced frames per result
5. Generates 4 comparison stick figure PDFs

FK output layout (NFK = 240 values):
  Segments 1-20 (pelvis, Rfemur, Rtibia, Rtalus, Rcalcaneus, Rtoes,
                  Lfemur, Ltibia, Ltalus, Lcalcaneus, Ltoes,
                  torso, Rhumerus, Rulna, Rradius, Rhand,
                  Lhumerus, Lulna, Lradius, Lhand)
  For each segment: 12 values [Ox, Oy, Oz, R11, R12, R13, R21, R22, R23, R31, R32, R33]
  Coordinates are in the MATLAB axes convention used by Gait3d:
    ground1 = X (forward), ground2 = Y (up), ground3 = Z (right)

Sagittal view (az=90, el=0 in MATLAB) = looking along the Z axis.
  Plot X (forward) vs Y (up) for the sagittal plane.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import xml.etree.ElementTree as ET

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.linewidth': 0.6,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path('/home/rzlin/eq56itaw/Documents/BiomechPriorVAE')
C_DIR = BASE_DIR / 'BioMAC-Sim-Toolbox/src/model/gait3d/c_files/gait3d_pelvis213'
OSIM_FILE = BASE_DIR / 'BioMAC-Sim-Toolbox/src/model/gait3d/osim_files/gait3d_pelvis213.osim'
SIM_DIR = BASE_DIR / 'SimResult_Extraction'
OUT_DIR = BASE_DIR / 'these-latex-template-main/Bilder/results'

# ── Model constants ───────────────────────────────────────────────────────────
NDOF = 33
NFKSEG = 20
NFK = 12 * NFKSEG
N_PARAM = 280  # sizeof(param_struct) / sizeof(double)

# Segment ordering in FK output (1-based in MATLAB, 0-based here)
# pelvis=0, Rfemur=1, Rtibia=2, Rtalus=3, Rcalcaneus=4, Rtoes=5,
# Lfemur=6, Ltibia=7, Ltalus=8, Lcalcaneus=9, Ltoes=10,
# torso=11, Rhumerus=12, Rulna=13, Rradius=14, Rhand=15,
# Lhumerus=16, Lulna=17, Lradius=18, Lhand=19
SEG_PELVIS = 0
SEG_RFEMUR = 1
SEG_RTIBIA = 2
SEG_RTALUS = 3
SEG_RCALCN = 4
SEG_RTOES = 5
SEG_LFEMUR = 6
SEG_LTIBIA = 7
SEG_LTALUS = 8
SEG_LCALCN = 9
SEG_LTOES = 10
SEG_TORSO = 11
SEG_RHUMERUS = 12

# ── Step 1: Compile the FK shared library ─────────────────────────────────────

def compile_fk_library() -> ctypes.CDLL:
    """Compile gait3d_pelvis213_FK_al.c and return loaded library."""
    so_path = Path(tempfile.gettempdir()) / 'gait3d_fk.so'
    c_file = C_DIR / 'gait3d_pelvis213_FK_al.c'

    # Recompile if needed
    if not so_path.exists() or so_path.stat().st_mtime < c_file.stat().st_mtime:
        cmd = [
            'gcc', '-shared', '-fPIC', '-O2',
            '-I', str(C_DIR),
            '-o', str(so_path),
            str(c_file),
            '-lm',
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'gcc failed:\n{result.stderr}')
        print(f'Compiled {so_path}')
    else:
        print(f'Using cached library {so_path}')

    lib = ctypes.CDLL(str(so_path))
    lib.gait3d_pelvis213_FK_al.restype = None
    lib.gait3d_pelvis213_FK_al.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # param_struct* par
        ctypes.POINTER(ctypes.c_double),  # q[NDOF]
        ctypes.POINTER(ctypes.c_double),  # qd[NDOF]
        ctypes.POINTER(ctypes.c_double),  # qdd[NDOF]
        ctypes.POINTER(ctypes.c_double),  # fk[NFK]
        ctypes.POINTER(ctypes.c_double),  # dfk_dq[NFK][NDOF]
        ctypes.POINTER(ctypes.c_double),  # fkdot[NFK]
        ctypes.POINTER(ctypes.c_double),  # dfkdot_dq[NFK][NDOF]
    ]
    return lib


# ── Step 2: Parse osim and build param_struct array ───────────────────────────

def fit_spline_poly4(spline_el: ET.Element) -> np.ndarray:
    """Fit a 4th-degree polynomial to a SimmSpline element.

    Returns coefficients [c4, c3, c2, c1, c0] for c4*q^4 + c3*q^3 + ... + c0.
    """
    x_text = spline_el.find('x').text.strip()
    y_text = spline_el.find('y').text.strip()
    x = np.array([float(v) for v in x_text.split()])
    y = np.array([float(v) for v in y_text.split()])
    return np.polyfit(x, y, 4)  # highest degree first


def build_param_struct(osim_file: Path) -> np.ndarray:
    """Parse the osim file and build the 280-element param_struct array.

    param_struct field layout (all doubles, 0-indexed):
      [0]   gravity_x
      [1]   gravity_y
      [2]   gravity_z
      [3]   bodyweight
      [4]   airdrag
      [5]   wind
      [6..185]  inertial params for 18 segments (10 each):
                 M, CMx, CMy, CMz, Ixx, Iyy, Izz, Ixy, Iyz, Ixz
                 order: pelvis, torso, Rfemur, Rtibia, Rcalcaneus, Rtoes,
                        Rhumerus, Rulna, Rradius, Rhand,
                        Lfemur, Ltibia, Lcalcaneus, Ltoes,
                        Lhumerus, Lulna, Lradius, Lhand
      [186..213] joint axis orientations (28):
                 Rankle1,2,3  Rsubtalar1,2,3  Rmtp1,3  Relbow1,2,3  Rraduln1,2,3
                 Lankle1,2,3  Lsubtalar1,2,3  Lmtp1,3  Lelbow1,2,3  Lraduln1,2,3
      [214..215] back_x, back_y
      [216..218] Rhip_x, Rhip_y, Rhip_z
      [219..223] Rknee_x1..x5  (poly coefficients, deg4 to deg0)
      [224..228] Rknee_y1..y5
      [229]      Rankle_y
      [230..232] Rsubtalar_x,y,z
      [233..235] Rmtp_x,y,z
      [236..238] Racromial_x,y,z
      [239..241] Relbow_x,y,z
      [242..244] Rraduln_x,y,z
      [245..247] Rwrist_x,y,z
      [248..250] Lhip_x,y,z
      [251..255] Lknee_x1..x5
      [256..260] Lknee_y1..y5
      [261]      Lankle_y
      [262..264] Lsubtalar_x,y,z
      [265..267] Lmtp_x,y,z
      [268..270] Lacromial_x,y,z
      [271..273] Lelbow_x,y,z
      [274..276] Lraduln_x,y,z
      [277..279] Lwrist_x,y,z
    """
    tree = ET.parse(str(osim_file))
    root = tree.getroot()

    par = np.zeros(N_PARAM, dtype=np.float64)

    # ── Gravity and body params ──────────────────────────────────────────────
    par[0] = 0.0    # gravity_x
    par[1] = -9.81  # gravity_y
    par[2] = 0.0    # gravity_z
    par[3] = 75.0 * 9.81  # bodyweight (placeholder, not used for FK)
    par[4] = 0.0    # airdrag
    par[5] = 0.0    # wind

    # ── Segment inertial parameters ──────────────────────────────────────────
    # Map osim body name -> index in segment order
    seg_order = [
        'pelvis', 'torso',
        'femur_r', 'tibia_r', 'calcn_r', 'toes_r',
        'humerus_r', 'ulna_r', 'radius_r', 'hand_r',
        'femur_l', 'tibia_l', 'calcn_l', 'toes_l',
        'humerus_l', 'ulna_l', 'radius_l', 'hand_l',
    ]
    # Collect body mass/inertia from osim
    body_params = {}
    for body in root.iter('Body'):
        name = body.get('name', '')
        if name == 'ground':
            continue
        mass_el = body.find('mass')
        cm_el = body.find('mass_center')
        if mass_el is None:
            continue
        m = float(mass_el.text)
        cm = [float(v) for v in cm_el.text.split()] if cm_el is not None else [0, 0, 0]
        ixx = float(body.findtext('inertia_xx', '0'))
        iyy = float(body.findtext('inertia_yy', '0'))
        izz = float(body.findtext('inertia_zz', '0'))
        ixy = float(body.findtext('inertia_xy', '0'))
        ixz = float(body.findtext('inertia_xz', '0'))
        iyz = float(body.findtext('inertia_yz', '0'))
        body_params[name] = (m, cm, [ixx, iyy, izz, ixy, iyz, ixz])

    for i, seg_name in enumerate(seg_order):
        base = 6 + i * 10
        if seg_name in body_params:
            m, cm, I = body_params[seg_name]
            par[base + 0] = m
            par[base + 1] = cm[0]
            par[base + 2] = cm[1]
            par[base + 3] = cm[2]
            par[base + 4] = I[0]  # Ixx
            par[base + 5] = I[1]  # Iyy
            par[base + 6] = I[2]  # Izz
            par[base + 7] = I[3]  # Ixy
            par[base + 8] = I[4]  # Iyz
            par[base + 9] = I[5]  # Ixz

    # ── Joint axis orientations ──────────────────────────────────────────────
    # From osim rotation1 axes for each joint
    joint_axes = {
        'ankle_r':      (-0.10501355, -0.17402245, 0.97912632),
        'subtalar_r':   (0.78717961,   0.60474746, -0.12094949),
        'mtp_r':        (-0.5809544,   0.0,         0.81393611),  # mtp2=0 hard coded
        'elbow_r':      (0.22604696,   0.022269,    0.97386183),
        'radioulnar_r': (0.05639803,   0.99840646,  0.001952),
        'ankle_l':      (0.10501355,   0.17402245,  0.97912632),
        'subtalar_l':   (-0.78717961, -0.60474746, -0.12094949),
        'mtp_l':        (0.5809544,    0.0,         0.81393611),
        'elbow_l':      (-0.22604696, -0.022269,    0.97386183),
        'radioulnar_l': (-0.05639803, -0.99840646,  0.001952),
    }

    # Rankle1,2,3
    par[186], par[187], par[188] = joint_axes['ankle_r']
    # Rsubtalar1,2,3
    par[189], par[190], par[191] = joint_axes['subtalar_r']
    # Rmtp1, Rmtp3 (no mtp2)
    par[192] = joint_axes['mtp_r'][0]
    par[193] = joint_axes['mtp_r'][2]
    # Relbow1,2,3
    par[194], par[195], par[196] = joint_axes['elbow_r']
    # Rraduln1,2,3
    par[197], par[198], par[199] = joint_axes['radioulnar_r']
    # Lankle1,2,3
    par[200], par[201], par[202] = joint_axes['ankle_l']
    # Lsubtalar1,2,3
    par[203], par[204], par[205] = joint_axes['subtalar_l']
    # Lmtp1, Lmtp3
    par[206] = joint_axes['mtp_l'][0]
    par[207] = joint_axes['mtp_l'][2]
    # Lelbow1,2,3
    par[208], par[209], par[210] = joint_axes['elbow_l']
    # Lraduln1,2,3
    par[211], par[212], par[213] = joint_axes['radioulnar_l']

    # ── Joint position parameters ────────────────────────────────────────────
    # Extract from osim location_in_parent for each joint
    joint_locs = {}
    for body in root.iter('Body'):
        for joint in body.iter('Joint'):
            for cj in list(joint):
                jname = cj.get('name', '')
                if not jname:
                    continue
                loc = cj.find('location_in_parent')
                if loc is not None:
                    joint_locs[jname] = [float(v) for v in loc.text.split()]

    # Extract knee SimmSpline polynomial fits
    knee_r_x_poly = None
    knee_r_y_poly = None
    knee_l_x_poly = None
    knee_l_y_poly = None

    for body in root.iter('Body'):
        for joint in body.iter('Joint'):
            for cj in list(joint):
                jname = cj.get('name', '')
                if jname in ('knee_r', 'knee_l'):
                    for tf in cj.findall('.//TransformAxis'):
                        fname = tf.get('name', '')
                        ax_el = tf.find('axis')
                        if ax_el is None:
                            continue
                        ax = [float(v) for v in ax_el.text.split()]
                        sp = tf.find('.//SimmSpline')
                        if sp is not None:
                            coeffs = fit_spline_poly4(sp)
                            if jname == 'knee_r':
                                if abs(ax[0]) > 0.5:   # X axis (translation1)
                                    knee_r_x_poly = coeffs
                                elif abs(ax[1]) > 0.5:  # Y axis (translation2)
                                    knee_r_y_poly = coeffs
                            else:  # knee_l
                                if abs(ax[0]) > 0.5:
                                    knee_l_x_poly = coeffs
                                elif abs(ax[1]) > 0.5:
                                    knee_l_y_poly = coeffs

    # back
    if 'back' in joint_locs:
        par[214] = joint_locs['back'][0]  # back_x
        par[215] = joint_locs['back'][1]  # back_y

    # Rhip
    if 'hip_r' in joint_locs:
        par[216], par[217], par[218] = joint_locs['hip_r']

    # Rknee polynomials
    if knee_r_x_poly is not None:
        par[219:224] = knee_r_x_poly  # x1..x5
    if knee_r_y_poly is not None:
        par[224:229] = knee_r_y_poly  # y1..y5

    # Rankle_y
    if 'ankle_r' in joint_locs:
        par[229] = joint_locs['ankle_r'][1]  # y only

    # Rsubtalar
    if 'subtalar_r' in joint_locs:
        par[230], par[231], par[232] = joint_locs['subtalar_r']

    # Rmtp
    if 'mtp_r' in joint_locs:
        par[233], par[234], par[235] = joint_locs['mtp_r']

    # Racromial
    if 'acromial_r' in joint_locs:
        par[236], par[237], par[238] = joint_locs['acromial_r']

    # Relbow
    if 'elbow_r' in joint_locs:
        par[239], par[240], par[241] = joint_locs['elbow_r']

    # Rraduln
    if 'radioulnar_r' in joint_locs:
        par[242], par[243], par[244] = joint_locs['radioulnar_r']

    # Rwrist
    if 'radius_hand_r' in joint_locs:
        par[245], par[246], par[247] = joint_locs['radius_hand_r']

    # Lhip
    if 'hip_l' in joint_locs:
        par[248], par[249], par[250] = joint_locs['hip_l']

    # Lknee polynomials
    if knee_l_x_poly is not None:
        par[251:256] = knee_l_x_poly
    if knee_l_y_poly is not None:
        par[256:261] = knee_l_y_poly

    # Lankle_y
    if 'ankle_l' in joint_locs:
        par[261] = joint_locs['ankle_l'][1]

    # Lsubtalar
    if 'subtalar_l' in joint_locs:
        par[262], par[263], par[264] = joint_locs['subtalar_l']

    # Lmtp
    if 'mtp_l' in joint_locs:
        par[265], par[266], par[267] = joint_locs['mtp_l']

    # Lacromial
    if 'acromial_l' in joint_locs:
        par[268], par[269], par[270] = joint_locs['acromial_l']

    # Lelbow
    if 'elbow_l' in joint_locs:
        par[271], par[272], par[273] = joint_locs['elbow_l']

    # Lraduln
    if 'radioulnar_l' in joint_locs:
        par[274], par[275], par[276] = joint_locs['radioulnar_l']

    # Lwrist
    if 'radius_hand_l' in joint_locs:
        par[277], par[278], par[279] = joint_locs['radius_hand_l']

    return par


# ── Step 3: Run FK for a single q ────────────────────────────────────────────

def run_fk(lib: ctypes.CDLL, par: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Run FK for a single q vector.

    Returns fk array of shape (NFKSEG, 12):
      fk[i, 0:3]  = [Ox, Oy, Oz]  origin of segment i in world frame
      fk[i, 3:12] = rotation matrix row-wise
    """
    qd = np.zeros(NDOF)
    qdd = np.zeros(NDOF)
    fk_flat = np.zeros(NFK, dtype=np.float64)
    dfk_dq = np.zeros(NFK * NDOF, dtype=np.float64)
    fkdot = np.zeros(NFK, dtype=np.float64)
    dfkdot_dq = np.zeros(NFK * NDOF, dtype=np.float64)

    lib.gait3d_pelvis213_FK_al(
        par.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q.astype(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        qdd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fk_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dfk_dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fkdot.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dfkdot_dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    # FK output: flat array of NFK values, each segment has 12 consecutive values
    # Reshape to (NFKSEG, 12)
    # The C code writes: fk = [Ox; Oy; Oz; R11; R12; R13; R21; R22; R23; R31; R32; R33]
    # for each segment, concatenated.
    # So the flat array is: [seg1_Ox, seg1_Oy, ..., seg1_R33, seg2_Ox, ...]
    fk_mat = fk_flat.reshape(NFKSEG, 12)
    return fk_mat


# ── Step 4: Load mat files ────────────────────────────────────────────────────

def load_joints(path: Path) -> np.ndarray:
    """Load runningJoints mat file. Returns array of shape (33, N)."""
    m = sio.loadmat(str(path))
    if 'runningJoints' in m:
        return m['runningJoints'].astype(np.float64)
    raise KeyError(f"No 'runningJoints' key in {path}. "
                   f"Available: {[k for k in m if not k.startswith('_')]}")


# ── Step 5: Extract segment positions for stick figure ────────────────────────

def get_segment_positions(lib: ctypes.CDLL, par: np.ndarray,
                          q: np.ndarray) -> dict:
    """Compute FK and return named segment origin positions.

    Returns dict with X (forward) and Y (up) coordinates for each segment.
    The sagittal plane is X-Y (Z is lateral, shown as depth).
    """
    fk_mat = run_fk(lib, par, q)
    # fk_mat[i, 0:3] = [Ox, Oy, Oz] = [forward, up, lateral]
    # Subtract pelvis_tx to center the frame
    pelvis_tx = q[3]  # pelvis_tx is DOF index 3 (0-based)

    def origin(seg_idx: int) -> np.ndarray:
        """Return [X, Y] = [forward - pelvis_tx, up] for segment."""
        O = fk_mat[seg_idx, :3]
        return np.array([O[0] - pelvis_tx, O[1]])

    return {
        'pelvis':    origin(SEG_PELVIS),
        'Rfemur':    origin(SEG_RFEMUR),
        'Rtibia':    origin(SEG_RTIBIA),
        'Rtalus':    origin(SEG_RTALUS),
        'Rcalcn':    origin(SEG_RCALCN),
        'Rtoes':     origin(SEG_RTOES),
        'Lfemur':    origin(SEG_LFEMUR),
        'Ltibia':    origin(SEG_LTIBIA),
        'Ltalus':    origin(SEG_LTALUS),
        'Lcalcn':    origin(SEG_LCALCN),
        'Ltoes':     origin(SEG_LTOES),
        'torso':     origin(SEG_TORSO),
        'Rhumerus':  origin(SEG_RHUMERUS),
    }


# ── Drawing helpers ───────────────────────────────────────────────────────────

C_RIGHT = '#C44E52'   # red (right leg)
C_LEFT  = '#4C72B0'   # blue (left leg)
C_TORSO = '#2C3E50'   # dark charcoal
C_ARM   = '#888888'
C_GROUND = '#AAAAAA'
C_JOINT = '#FFFFFF'

LW_LIMB    = 2.8
LW_TORSO   = 3.5
LW_OUTLINE = LW_LIMB + 3.5
DOT_R = 0.028


def _line(ax, pts: list, color: str, lw: float, outline: bool = True,
          zorder_base: int = 2):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if outline:
        ax.plot(xs, ys, color='white', linewidth=lw + 3.5,
                solid_capstyle='round', zorder=zorder_base)
    ax.plot(xs, ys, color=color, linewidth=lw,
            solid_capstyle='round', zorder=zorder_base + 1)


def _dot(ax, pos, edge_color: str = '#333333', zorder: int = 6):
    c = plt.Circle(pos, DOT_R, color=C_JOINT, zorder=zorder,
                   linewidth=1.2, ec=edge_color)
    ax.add_patch(c)


def draw_pose_fk(ax, pos: dict):
    """Draw stick figure from FK segment positions."""
    p = pos

    # ── Left leg (drawn first so right overlaps) ──────────────────────────
    _line(ax, [p['pelvis'], p['Lfemur'], p['Ltibia'], p['Lcalcn'], p['Ltoes']],
          C_LEFT, LW_LIMB, zorder_base=2)

    # ── Right leg ─────────────────────────────────────────────────────────
    _line(ax, [p['pelvis'], p['Rfemur'], p['Rtibia'], p['Rcalcn'], p['Rtoes']],
          C_RIGHT, LW_LIMB, zorder_base=4)

    # ── Torso ─────────────────────────────────────────────────────────────
    _line(ax, [p['pelvis'], p['torso']],
          C_TORSO, LW_TORSO, zorder_base=8)

    # ── Head (circle) ─────────────────────────────────────────────────────
    # Estimate head position from torso direction
    torso_dir = p['torso'] - p['pelvis']
    torso_len = np.linalg.norm(torso_dir)
    if torso_len > 1e-6:
        torso_unit = torso_dir / torso_len
        head_r = 0.12
        head_c = p['torso'] + torso_unit * head_r
    else:
        head_r = 0.12
        head_c = p['torso'] + np.array([0, head_r])

    head = plt.Circle(head_c, head_r, color=C_TORSO,
                      fill=False, linewidth=LW_TORSO - 0.5, zorder=9)
    ax.add_patch(head)

    # ── Joint dots ────────────────────────────────────────────────────────
    for pos_pt, ec in [
        (p['pelvis'],  C_TORSO),
        (p['Rfemur'],  C_RIGHT),
        (p['Rtibia'],  C_RIGHT),
        (p['Rcalcn'],  C_RIGHT),
        (p['Lfemur'],  C_LEFT),
        (p['Ltibia'],  C_LEFT),
        (p['Lcalcn'],  C_LEFT),
        (p['torso'],   C_TORSO),
    ]:
        _dot(ax, pos_pt, edge_color=ec)


# ── Layout helpers ────────────────────────────────────────────────────────────

_X_STRIDE = 1.4   # horizontal spacing between frames (m)


def _phase_indices(n_nodes: int, n_phases: int) -> list[int]:
    return list(np.linspace(0, n_nodes - 1, n_phases).astype(int))


def _make_axes_grid(n_rows: int, n_phases: int, row_height: float = 3.5):
    col_w = 2.2
    left_margin = 1.0
    fig_w = left_margin + n_phases * col_w
    fig_h = n_rows * row_height + 0.5
    fig, axes = plt.subplots(
        n_rows, n_phases,
        figsize=(fig_w, fig_h),
        gridspec_kw={'hspace': 0.05, 'wspace': 0.0},
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    return fig, axes


def _render_row(axes_row, lib: ctypes.CDLL, par: np.ndarray,
                joints: np.ndarray, phases: list[int],
                phase_labels: list[str], row_idx: int, label: str):
    """Fill one row of axes with FK stick-figure frames."""
    pelvis_y = float(np.median(joints[4]))  # DOF 4 = pelvis_ty

    for k, (ax, idx) in enumerate(zip(axes_row, phases)):
        q = joints[:, idx]
        pos = get_segment_positions(lib, par, q)

        # Shift all positions so pelvis is centred horizontally
        px = k * _X_STRIDE
        for key in pos:
            pos[key] = pos[key] + np.array([px, 0])

        draw_pose_fk(ax, pos)

        ax.set_xlim(px - 0.85, px + 0.85)
        ax.set_ylim(-0.12, 2.10)
        ax.set_aspect('equal')

        # Ground line
        ax.axhline(0, color=C_GROUND, linewidth=0.9, zorder=-1)

        if row_idx == 0:
            ax.set_title(phase_labels[k], fontsize=9, pad=3, color='#333333')

        ax.set_xticks([])
        ax.set_yticks([])
        for s in ('top', 'right', 'left', 'bottom'):
            ax.spines[s].set_visible(False)

    axes_row[0].set_ylabel(label, fontsize=10.5, rotation=0,
                           ha='right', va='center', labelpad=8,
                           color='#222222')


def render_compare(lib: ctypes.CDLL, par: np.ndarray,
                   top_joints: np.ndarray, bot_joints: np.ndarray,
                   top_label: str, bot_label: str,
                   title: str, out_path: Path, n_phases: int = 7) -> None:
    """Two-row comparison montage."""
    phases = _phase_indices(top_joints.shape[1], n_phases)
    phases_b = _phase_indices(bot_joints.shape[1], n_phases)
    n_top = top_joints.shape[1]
    pct = [f'{int(round(100 * i / max(n_top - 1, 1)))}%' for i in phases]

    fig, axes = _make_axes_grid(2, n_phases)
    _render_row(axes[0], lib, par, top_joints, phases, pct, 0, top_label)
    _render_row(axes[1], lib, par, bot_joints, phases_b, pct, 1, bot_label)

    fig.suptitle(title, fontsize=12, y=1.00, color='#111111',
                 fontweight='medium')
    fig.tight_layout(rect=[0.07, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f'  wrote {out_path}')


def render_single(lib: ctypes.CDLL, par: np.ndarray,
                  joints: np.ndarray, label: str, title: str,
                  out_path: Path, n_phases: int = 7) -> None:
    """Single-row montage."""
    phases = _phase_indices(joints.shape[1], n_phases)
    n_nodes = joints.shape[1]
    pct = [f'{int(round(100 * i / max(n_nodes - 1, 1)))}%' for i in phases]

    fig, axes = _make_axes_grid(1, n_phases)
    _render_row(axes[0], lib, par, joints, phases, pct, 0, label)

    fig.suptitle(title, fontsize=12, y=1.02, color='#111111',
                 fontweight='medium')
    fig.tight_layout(rect=[0.07, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=220)
    plt.close(fig)
    print(f'  wrote {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print('Step 1: Compiling FK library...')
    lib = compile_fk_library()

    print('Step 2: Building param_struct from osim file...')
    par = build_param_struct(OSIM_FILE)
    print(f'  param_struct built ({N_PARAM} doubles)')

    print('Step 3: Loading mat files...')

    # noVAE walking - use the most recent runningJoints file matching speed13 era
    # The walking_noVAE_speed13.mat is a MATLAB class object; the runningJoints equivalent
    # is runningJoints_20260506_212827.mat (same run, smaller hip range = walking)
    novae_walk = load_joints(
        SIM_DIR / 'model_epoch100_novae/runningJoints_20260506_212827.mat')

    # noVAE running (speed27 = 2.7 m/s)
    # running_noVAE_speed27.mat is a MATLAB class; runningJoints_20260423_081642.mat
    # has the same timestamp and shows running kinematics (large hip flexion range)
    novae_run = load_joints(
        SIM_DIR / 'model_epoch100_novae/runningJoints_20260423_081642.mat')

    # M3 sf_B q_qdot_M walking
    m3_walk = load_joints(
        SIM_DIR / 'model_epoch100__vaemodel_sf_B_walk/q_qdot_M/runningJoints_VAE_20260512_024201_81_walk.mat')

    # M3 sf_B q_qdot_M running 2.73 m/s (from official _run folder)
    m3_run = load_joints(
        SIM_DIR / 'model_epoch100__vaemodel_sf_B_run/q_qdot_M/runningJoints_VAE_20260512_130742_81_run.mat')

    # M5 nll q_dot_F walking
    m5_qdotf_walk = load_joints(
        SIM_DIR / 'model_nll__vaemodel_nll_walk/q_dot_F/runningJoints_VAE_20260514_035240_58_walk.mat')

    # M5 nll q_M walking
    m5_qm_walk = load_joints(
        SIM_DIR / 'model_nll__vaemodel_nll_walk/q_M/runningJoints_VAE_20260514_030228_54_walk.mat')

    print('Step 4: Generating PDFs...')

    # PDF 1: Walking comparison (noVAE vs M3)
    print('  [1/4] stick_compare_walk.pdf')
    render_compare(
        lib, par,
        novae_walk, m3_walk,
        'No-VAE (baseline)',
        r'M3 ($\mathsf{sf\_B}$, $q$+$\dot{q}$+$M$)',
        'Walking, 1.33 m/s',
        OUT_DIR / 'stick_compare_walk.pdf',
    )

    # PDF 2: Running comparison (noVAE vs M3 2.3 m/s)
    print('  [2/4] stick_compare_run.pdf')
    render_compare(
        lib, par,
        novae_run, m3_run,
        'No-VAE (baseline)',
        r'M3 ($\mathsf{sf\_B}$, $q$+$\dot{q}$+$M$, 2.3 m/s)',
        'Running',
        OUT_DIR / 'stick_compare_run.pdf',
    )

    # PDF 3: M5 q_dot_F walking (single row)
    print('  [3/4] stick_M5_q_dot_F_walk.pdf')
    render_single(
        lib, par,
        m5_qdotf_walk,
        r'M5 ($\mathsf{nll}$, $\dot{q}$+$F$)',
        r'Walking, 1.33 m/s -- M5 nll $\dot{q}$+$F$',
        OUT_DIR / 'stick_M5_q_dot_F_walk.pdf',
    )

    # PDF 4: M3 good vs M5 bad walking comparison
    print('  [4/4] stick_compare_M3good_vs_M5bad_walk.pdf')
    render_compare(
        lib, par,
        m3_walk, m5_qm_walk,
        r'M3 ($\mathsf{sf\_B}$, $q$+$\dot{q}$+$M$)',
        r'M5 ($\mathsf{nll}$, $q$+$M$)',
        'Walking comparison: M3 vs M5 q+M',
        OUT_DIR / 'stick_compare_M3good_vs_M5bad_walk.pdf',
    )

    print('\nDone. All PDFs written to:')
    for f in ['stick_compare_walk.pdf', 'stick_compare_run.pdf',
              'stick_M5_q_dot_F_walk.pdf', 'stick_compare_M3good_vs_M5bad_walk.pdf']:
        p = OUT_DIR / f
        if p.exists():
            print(f'  {p}  ({p.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
