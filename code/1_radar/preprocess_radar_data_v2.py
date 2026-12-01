'''
This program is used to load in and preprocess the 3D radar data from 
the Mustang radar. The data is converted from a channel frequency response
to a point cloud and angular depth image. Here the user can choose to apply
MUSIC super resolution and CFAR processing.

Created by: Sean Farrell
Date: 7/7/26

v2 (copy of spartan/preprocess_radar_data_v1.py, original left untouched):
  - CFAR detection runs on all beams in one batch instead of a per-beam loop
  - --select chooses which CFAR detections become points in each beam:
        nearest   : first detection in range (v1 behavior, the default)
        strongest : highest-power detection
        peaks     : every local power peak inside the detected bins
                    (one point per detected lobe, multiple lobes per beam)
        all       : every detected range bin
    --max-peaks N keeps only the N strongest points per beam (peaks / all)
  - range / reflectivity / xyz images hold the strongest selected point per
    beam (identical to v1 for nearest; for strongest it is the same point)
  - settings (input file, crop window, CFAR, saving, plots) are CLI flags
  - extra saved keys: ptc_pfa, ptc_idx (range/az/el index of every point in
    the uncropped datacube), select_mode, cfar_params, crop_params

Example:
  python preprocess_radar_data_v2.py --input scan_315_data.mat --select peaks --save
'''

import argparse
import torch
import torch.nn.functional as F
import os

import numpy as np
from scipy.io import loadmat

import matplotlib.pyplot as plt

import radar_bin_adapter
# open3d is imported only when the point cloud window is shown


'''
CFAR Detector 1D Range Profiles
'''
class CFARDetector1D:
    def __init__(self, leading_win, lagging_win, guard_win, pfa=1e-5,
                 device='cpu',dtype=torch.DoubleTensor):
        """
        leading_win: Number of training cells before the guard cells
        lagging_win: Number of training cells after the guard cells
        guard_win:   Number of guard cells on EACH side of the CUT
        pfa:         Desired Probability of False Alarm
        """
        self.L = leading_win
        self.R = lagging_win
        self.G = guard_win
        self.N = self.L + self.R  # Total number of training cells
        self.device=device
        self.Npfa = pfa.shape       # number of thresholds to compare against
        self.pfa = pfa[None,:,None]
        
        # Calculate the threshold scaling factor alpha
        # For CA-CFAR: alpha = N * (Pfa^(-1/N) - 1)
        self.alpha = (self.N * (self.pfa**(-1/self.N) - 1))
        
        # Construct the convolution kernel
        # Pattern: [Leading Training] [Guard] [CUT] [Guard] [Lagging Training]
        kernel_size = self.L + self.G + 1 + self.G + self.R
        kernel = torch.zeros(kernel_size)
        
        # Fill training cell weights (averaging)
        kernel[:self.L] = 1.0 / self.N
        kernel[-self.R:] = 1.0 / self.N
        
        # Reshape for torch.nn.functional.conv1d: (out_channels, in_channels, kernel_width)
        self.kernel = kernel.view(1, 1, -1).to(device=device,dtype=dtype)

    def detect(self, x):
        """
        x: Input tensor (1D range profile) of shape (N_samples) or (Batch, N_samples)
        """
        if x.dim() == 1:
            x = x.view(1, 1, -1)
        elif x.dim() == 2:
            x = x.unsqueeze(1)

        # 1. Padding to keep the output size the same as input
        padding_size = self.kernel.shape[-1] // 2
        x_padded = F.pad(x, (padding_size, padding_size), mode='reflect')

        # 2. Calculate noise power estimate using convolution
        # This computes the average of the training windows for every position
        noise_estimate = F.conv1d(x_padded, self.kernel)

        # 3. Calculate Threshold
        threshold = noise_estimate * self.alpha

        # 4. Binary detection
        detections_tot = (x > threshold)  #[1,Npfa,Nf]

        detections = torch.sum(detections_tot,dim=1,keepdims=True) #return detection if any pass
        idx = detections[0,0,:] > 0
        detections[:,:,idx] = True

        # assign best pfa for each detected point
        detect_pfa = 1/torch.max((1/torch.repeat_interleave(self.pfa,x.shape[-1],dim=-1)) * detections_tot,dim=1).values.squeeze()

        return detections, threshold, detect_pfa

    def detect_batch(self, x):
        """
        Same detector as detect(), applied to many range profiles at once.

        x: power profiles of shape (Batch, N_samples)
        returns
            detections: (Batch, N_samples) bool, True where any pfa passes
            threshold:  (Batch, Npfa, N_samples)
            detect_pfa: (Batch, N_samples) smallest pfa passed (inf if none)
        """
        x = x.unsqueeze(1)                                   # [B,1,N]
        padding_size = self.kernel.shape[-1] // 2
        x_padded = F.pad(x, (padding_size, padding_size), mode='reflect')
        noise_estimate = F.conv1d(x_padded, self.kernel)     # [B,1,N]
        threshold = noise_estimate * self.alpha              # [B,Npfa,N]

        detections_tot = (x > threshold)                     # [B,Npfa,N]
        detections = detections_tot.any(dim=1)               # [B,N]

        inv_pfa = 1 / self.pfa                               # [1,Npfa,1]
        detect_pfa = 1 / torch.max(inv_pfa * detections_tot, dim=1).values

        return detections, threshold, detect_pfa


SELECT_MODES = ("nearest", "strongest", "peaks", "all")

def select_detections(power, detections, mode, max_peaks=0):
    '''
    Choose which CFAR detections in each range profile become points.

    power:      [B,Nr] power range profiles
    detections: [B,Nr] bool CFAR mask
    mode:       nearest | strongest | peaks | all
    max_peaks:  for peaks/all, keep only the strongest N per beam (0 = no limit)
    returns [B,Nr] bool mask of selected bins
    '''
    B, Nr = detections.shape
    neg_inf = torch.tensor(float('-inf'), device=power.device, dtype=power.dtype)
    # power outside the detections is ignored for every mode
    p_det = torch.where(detections, power, neg_inf)
    has_det = detections.any(dim=1)
    beams = torch.arange(B, device=power.device)

    if mode in ("nearest", "strongest"):
        if mode == "nearest":
            idx = detections.to(torch.uint8).argmax(dim=1)   # first True
        else:
            idx = p_det.argmax(dim=1)
        selected = torch.zeros_like(detections)
        selected[beams[has_det], idx[has_det]] = True
        return selected

    if mode == "peaks":
        # local maxima of the masked profile -> every detected lobe gets
        # at least one point; plateaus keep only their first bin. The first and
        # last bin of the range window are never peaks: a profile still falling
        # at rmin (near-range leakage) would otherwise put a point on every beam
        left = F.pad(p_det[:, :-1], (1, 0), value=float('inf'))    # p[i-1]
        right = F.pad(p_det[:, 1:], (0, 1), value=float('inf'))    # p[i+1]
        selected = detections & (p_det > left) & (p_det >= right)
    elif mode == "all":
        selected = detections.clone()
    else:
        raise ValueError(f"unknown select mode '{mode}', use one of {SELECT_MODES}")

    if max_peaks > 0 and max_peaks < Nr:
        score = torch.where(selected, power, neg_inf)
        top_val, top_idx = torch.topk(score, max_peaks, dim=1)
        keep = torch.zeros_like(selected)
        keep.scatter_(1, top_idx, top_val > float('-inf'))
        selected = selected & keep

    return selected


'''
Helper functions
'''
def ptc_geometric_filt(vr,vaz,data):
    data_r_filt = data[vr,...]
    data_az_filt = data_r_filt[:,vaz,:]

    return data_az_filt

def sph2cart(az,elev,r,z_offset):
    z = ((r * torch.sin(elev)) + z_offset)[...,None]
    rcoselev = r * torch.cos(elev)
    x = (rcoselev * torch.cos(az))[...,None]
    y = (rcoselev * torch.sin(az))[...,None]

    pos = torch.cat((x,y,z),dim=-1)
    return pos

def range2color(points,cmap_name='turbo'):
    dist = np.linalg.norm(points.cpu().numpy(),axis=1)
    max_dist = dist.max()
    min_dist = dist.min()

    # normalize distances between [0,1] for colormap
    norm_dist = (dist-min_dist) / (max_dist - min_dist)

    colormap = plt.get_cmap(cmap_name) #(e.g., 'viridis', 'jet', 'magma')
    colors = colormap(norm_dist)[:,:3]  # take only RGB values
    return colors


def reflect2color(reflectivity,cmap_name='turbo'):
    max_reflect = reflectivity.max()
    min_reflect = reflectivity.min()

    # normalize distances between [0,1] for colormap
    norm_reflect = (reflectivity-min_reflect) / (max_reflect - min_reflect)

    colormap = plt.get_cmap(cmap_name) #(e.g., 'viridis', 'jet', 'magma')
    colors = colormap(norm_reflect)[:,:3]  # take only RGB values
    return colors


def genHankel(cfr,Nf,L,device='cpu'):
    '''
    Create Hankel matrix from channel frequency response
    
    :param H: Description
    :param L: Description
    :param device: Description
    '''
    h = torch.zeros((Nf-L,L),dtype=torch.cfloat,device=device)
    for ii in range(Nf-L):
        h[ii,:] = cfr[ii:ii+L,...].squeeze()
    
    return h

def runAllPoleRootMusic(cfr,win_sz,N_choose,df,range_max,device='cpu',
                        verbose=False):
    # The steps are as follows:
    # 1) Hankel matrices are created for each subband
    # 2) SVD to find noise subspace, construct noise correlation matrix
    # 3) perform root-MUSIC to find roots --> directions orthogonal to noise subspace
    # 4) choose roots near unit circle
    # 5) convert roots to delays and synthesize wideband measurement
    Nf = cfr.shape[0]
    corr_len = Nf//win_sz
    h1 = genHankel(cfr,Nf,corr_len,device)

    # combine the subband Hankel matrices into one matrix
    h = h1 #torch.cat((h1,h2),dim=0)

    # 2) SVD decomposition to determine noise subspace
    u,s,v = torch.linalg.svd(h,full_matrices=False)

    if verbose:
        plt.figure()
        plt.plot(s.cpu().numpy())
        plt.title("Singular Values Hankel Matrix Subband 1")

    # extract the noise subspace -- assuming we know the singular value cutoff
    En1 = v[N_choose:,:].conj().T

    # 3) Root-MUSIC Algorithm
    Rn1 = En1 @ En1.conj().T        # noise correlation matrix

    # polynomial coefficients = coeff[k] = sum of k-th diagonal of Rn
    coeff = []
    for kk in range(-(corr_len-1),corr_len):
        coeff.append(torch.sum(torch.diagonal(Rn1,offset=kk)))
    coeff = torch.stack(coeff)

    # now find root of polynomial using the solved coefficients
    # np.roots expects descending powers: z^(L-1) ... z^0 ... z^-(L-1)
    # We multiply by z^(L-1) to get a standard polynomial
    coeff_np = coeff.detach().cpu().numpy()
    roots = np.roots(coeff_np[::-1]) # descending order of poly powers

    dist_to_circle = np.abs(np.abs(roots) - 1)
    best_indices = np.argsort(dist_to_circle)[:N_choose*2]
    roots_scat = roots[best_indices]

    if verbose:
        theta_plt = np.linspace(0,2*np.pi,100)
        plt.figure()
        plt.plot(np.cos(theta_plt),np.sin(theta_plt),'-',c="black")
        plt.scatter(np.real(roots),np.imag(roots))
        plt.scatter(np.real(roots_scat),np.imag(roots_scat),c="red")
        plt.title("Roots")
        plt.axis("equal")
    
    # 5) convert the roots to delays
    angles_scat = np.angle(roots_scat)[::2]     # every root has pairs z and 1/z, select one element from the pair
    dist =-1*(-angles_scat * 3e8) / (4 * np.pi * df)

    # Ensure result is positive within the first unambiguous window
    dist = dist % range_max

    return dist, coeff, roots_scat





'''
Input loading (.bin / .npz via radar_bin_adapter, or a MATLAB .mat)
'''
def load_input(path, combine, cache=None):
    '''
    returns dict with
        cubes(az_idx) -> list of float64 [Nf,len(az_idx),Ne] frequency cubes
                         (one per pass for power4, otherwise one combined cube)
        range_bins [Nr_full], az_bins_raw [Na] deg, el_bins_raw [Ne] deg,
        az_grid / el_grid [Na,Ne] rad (beam-steered), fftSize, height_above_ground
    '''
    ext = os.path.splitext(path)[1].lower()

    if ext == ".mat":
        matdata = loadmat(path)
        print(matdata.keys())
        if combine != "mean4":
            print(f"WARNING: --combine {combine} ignored, a .mat holds an already combined data_if")
        data_if = matdata["data_if"]
        az_all, el_all = matdata["az_bins_all"], matdata["el_bins_all"]
        rbins_all = matdata["range_bins_all"]
        range_bins = np.asarray(matdata["range_bins"]).ravel()
        # the *_all grids are repmat copies (single_scan.m); keep one slice
        if not (np.allclose(az_all[0], az_all[-1]) and np.allclose(el_all[0], el_all[-1])
                and np.allclose(rbins_all[:, 0, 0], range_bins)):
            raise ValueError("az/el/range_bins_all are not repmat grids; v2 cannot use this .mat")
        return dict(
            kind="mat", combine="from .mat", shape=tuple(data_if.shape),
            cubes=lambda az_idx: [data_if[:, az_idx, :]],
            range_bins=range_bins,
            az_bins_raw=np.asarray(matdata["az_bins_raw"]).ravel(),
            el_bins_raw=np.asarray(matdata["el_bins_raw"]).ravel(),
            az_grid=np.asarray(az_all[0]), el_grid=np.asarray(el_all[0]),
            fftSize=int(matdata["fftSize"].item()),
            height_above_ground=1.5,
        )

    d = radar_bin_adapter.load_radar(path, cache=cache)
    scans = d["scans"]                       # int16 [4,Nf,Na,Ne]

    def cubes(az_idx):
        sc = scans[:, :, az_idx, :]
        if combine == "power4":
            return [sc[i].astype(np.float64) for i in range(4)]
        return [radar_bin_adapter.combine_scans(sc, combine)]

    return dict(
        kind=os.path.splitext(path)[1][1:], combine=combine, shape=tuple(scans.shape[1:]),
        cubes=cubes, range_bins=d["range_bins"],
        az_bins_raw=d["az_bins_raw"], el_bins_raw=d["el_bins_raw"],
        az_grid=d["az_grid"], el_grid=d["el_grid"],
        fftSize=d["fftSize"], height_above_ground=d["height_above_ground"],
    )


def range_power(cubes, fftSize, valid_rbins, device):
    '''
    Hamming window + FFT along frequency, keep the positive half, then the
    kept range bins. Returns the power |RC|^2, averaged over the cubes
    (several cubes only for power4). Output [Nr,Na,Ne] float64.
    '''
    power = None
    for cube in cubes:
        x = torch.as_tensor(cube, device=device)
        Nf = x.shape[0]
        nn = torch.linspace(0,Nf-1,Nf,device=device)   # float32 as in v1
        w_ham = (25/46) - (1-(25/46))*torch.cos(((2*torch.pi)/Nf) * nn)
        x = x * w_ham[:,None,None]
        # real IF samples: rfft gives the same first fftSize/2 bins as fft
        rc = torch.fft.rfft(x,fftSize,dim=0) if not torch.is_complex(x) else torch.fft.fft(x,fftSize,dim=0)
        rc = rc[0:fftSize//2]
        if valid_rbins is not None:
            rc = rc[valid_rbins]
        p = torch.abs(rc) ** 2
        power = p if power is None else power + p
    return power / len(cubes)


def parse_args():
    p = argparse.ArgumentParser(
        description="Mustang radar .bin/.npz/.mat -> CFAR point cloud + range/reflectivity images")
    p.add_argument("--input", required=True,
                   help="raw capture .bin, cache .npz from radar_bin_adapter, or a MATLAB .mat "
                        "(needs data_if, range_bins(_all), az/el_bins_all, az/el_bins_raw, fftSize)")
    p.add_argument("--combine", choices=radar_bin_adapter.COMBINE_MODES, default="mean4",
                   help="how the 4 raster passes are combined (.bin/.npz only; a .mat already "
                        "holds a combined data_if). power4 = average |range profile|^2 of the passes")
    p.add_argument("--cache", default=None,
                   help=".bin only: .npz cache path; loaded if it matches the .bin, written otherwise")
    p.add_argument("--select", choices=SELECT_MODES, default="nearest",
                   help="which CFAR detections to keep per beam (default: nearest, as in v1)")
    p.add_argument("--max-peaks", type=int, default=0,
                   help="peaks/all: keep only the N strongest points per beam (0 = no limit)")
    # crop window
    p.add_argument("--rmin", type=float, default=2.2, help="min range [m]")
    p.add_argument("--rmax", type=float, default=12.0, help="max range [m]")
    p.add_argument("--azmin", type=float, default=-30.0, help="min azimuth [deg]")
    p.add_argument("--azmax", type=float, default=30.0, help="max azimuth [deg]")
    p.add_argument("--height", type=float, default=None,
                   help="radar height above ground added to z [m] (default 1.5)")
    # CFAR
    p.add_argument("--pfa", type=float, nargs="+", default=[1e-5],
                   help="one or more false-alarm rates; a bin is detected if any passes")
    p.add_argument("--cfar-lead", type=int, default=25, help="leading training cells")
    p.add_argument("--cfar-lag", type=int, default=25, help="lagging training cells")
    p.add_argument("--cfar-guard", type=int, default=2, help="guard cells on each side")
    p.add_argument("--detector", choices=("cfar", "floor"), default="cfar",
                   help="cfar = CA-CFAR (v1); floor = power more than --floor-db above the median "
                        "of the beam's range profile. CA-CFAR misses extended targets (a body, "
                        "an object on a body) because they fill their own training cells")
    p.add_argument("--floor-db", type=float, default=25.0,
                   help="floor detector: margin above the per-beam median power [dB]")
    # output
    p.add_argument("--save", action="store_true", help="save the npy data dictionary")
    p.add_argument("--save-dir", default=None,
                   help="output folder (default: folder of --input)")
    p.add_argument("--save-name", default="radar_data.npy")
    p.add_argument("--no-plot", action="store_true",
                   help="skip all matplotlib / Open3D windows")
    p.add_argument("--demo-beam", type=int, nargs=2, default=[233, 40], metavar=("AZ", "EL"),
                   help="az/el index of the beam used for the example range-profile plots")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        print("Device count?", torch.cuda.device_count())
        print("Current device?", torch.cuda.current_device())
        print("Device name? ", torch.cuda.get_device_name(torch.cuda.current_device()))
    else:
        print('Device: ', device)

    filePath = args.input
    radarDir = os.path.dirname(os.path.abspath(filePath))
    show_plots = not args.no_plot

    '''
    Load in Experimental Data
    '''
    src = load_input(filePath, args.combine, args.cache)
    rbin_vec = torch.tensor(src["range_bins"],device=device)[None,:]     # [1,Nr_full]
    azbin_vec = torch.tensor(src["az_bins_raw"],device=device)[None,:]   # [1,Na] deg
    elbin_vec = torch.tensor(src["el_bins_raw"],device=device)[None,:]   # [1,Ne] deg
    fftSize = src["fftSize"]
    df = 1.07551e6  # frequency spacing based on range resolution and fft size

    if args.height is None:
        args.height = src["height_above_ground"]
    height_above_ground = torch.tensor(args.height,device=device)  # fixed based on radar geometry

    print(f"Input: {src['kind']}, combine: {src['combine']}")
    print(f"Shape of datacube: {src['shape']}")
    print(rbin_vec.shape)
    print(fftSize)
    print(rbin_vec[0,1] - rbin_vec[0,0])

    pfa = torch.tensor(args.pfa,device=device)
    cfar = CFARDetector1D(leading_win=args.cfar_lead,lagging_win=args.cfar_lag,
                          guard_win=args.cfar_guard, #[35,35,3,pfa=1e-5], [20,20,5,pfa=1e-4]
                          pfa=pfa,device=device,dtype=torch.float64)

    if show_plots:
        da, de = args.demo_beam
        tt = range_power(src["cubes"](np.array([da]))[..., de:de+1],
                         fftSize, None, device).reshape(1,-1)   # [1,Nr_full]
        plt.figure()
        plt.plot(rbin_vec.squeeze().cpu().numpy(),torch.sqrt(tt).squeeze().cpu().numpy())
        plt.title(f"Range Profile (az idx {da}, el idx {de})")
        plt.xlabel("m")
        plt.ylabel("Amplitude")

        detections, threshold, detect_pfa = cfar.detect(tt)
        demo_sel = select_detections(tt, detections[:,0,:].bool(), args.select, args.max_peaks)

        detections = detections.float() * torch.max(tt)
        rv = rbin_vec.squeeze().cpu().numpy()
        plt.figure()
        plt.plot(rv,tt.squeeze().cpu().numpy(),label="data")
        plt.plot(rv,threshold[0,0,:].cpu().numpy().squeeze(),label="CFAR Thresh")
        plt.scatter(rv,detections.cpu().numpy().squeeze(),marker='.',label="Detected",
                 c=detect_pfa.cpu().numpy(),cmap="viridis")
        sel_np = demo_sel.squeeze().cpu().numpy()
        plt.scatter(rv[sel_np],tt.squeeze().cpu().numpy()[sel_np],marker='x',c='red',
                    label=f"Selected ({args.select})")
        plt.title("Range Profile - CFAR Detection")
        plt.xlabel("m")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.colorbar()

        plt.show()

    '''
    Extract Radar Point Cloud
    '''
    # In this section geometric filters and hard thresholding
    # is used to extract a pointcloud from the radar data
    rmin = args.rmin      # min range [m]
    rmax = args.rmax      # max range [m] 10.0, 40.0
    azmin = args.azmin    # min azimuth angle [deg] -15
    azmax = args.azmax    # max azimuth angle [deg] 15
    hard_thresh = -45      #[dB]

    valid_rbins = ((rbin_vec >= rmin) * (rbin_vec <= rmax)).squeeze()
    valid_azbins = ((azbin_vec >= azmin) * (azbin_vec <= azmax)).squeeze()
    # indices of the kept bins in the uncropped datacube
    valid_r_idx = torch.nonzero(valid_rbins).squeeze(1)
    valid_az_idx = torch.nonzero(valid_azbins).squeeze(1)

    rbins_filt_vec = rbin_vec[:,valid_rbins].squeeze()  #valid range bins

    # range compression only for the kept azimuths (the FFT is per beam), then
    # keep the kept range bins: power cube [Nr,Na,Ne]
    data_sqld = range_power(src["cubes"](valid_az_idx.cpu().numpy()),
                            fftSize, valid_rbins, device)
    print(f"Shape of Range Compressed power: {data_sqld.shape}")

    # convert from spherical to cartesian coordinates
    az_grid = torch.tensor(src["az_grid"],device=device)[valid_az_idx][None,...]   # [1,Na,Ne] rad
    el_grid = torch.tensor(src["el_grid"],device=device)[valid_az_idx][None,...]
    coords = sph2cart(az_grid,el_grid,rbins_filt_vec[:,None,None],height_above_ground)
    print(f"Shape of coords: {coords.shape}")

    # apply CFAR threshold to all scanned angles at once
    [Nr,Na,Ne] = data_sqld.shape

    # one row per beam: [Na*Ne, Nr]
    power_beams = data_sqld.permute(1,2,0).reshape(Na*Ne,Nr)
    det_beams, _, pfa_beams = cfar.detect_batch(power_beams)
    if args.detector == "floor":
        # per-beam noise floor = median of the cropped range profile
        floor = power_beams.median(dim=1, keepdim=True).values
        det_beams = power_beams > floor * 10 ** (args.floor_db / 10)
        pfa_beams = torch.full_like(power_beams, float('nan'))
    sel_beams = select_detections(power_beams, det_beams, args.select, args.max_peaks)

    n_det = int(det_beams.sum())
    n_sel = int(sel_beams.sum())
    n_beams_hit = int(sel_beams.any(dim=1).sum())
    print(f"Detection ({args.detector}): {n_det} detected bins, {n_sel} selected ({args.select}), "
          f"{n_beams_hit}/{Na*Ne} beams with a point")

    # images: strongest selected point per beam (the only point for nearest/strongest)
    has_pt = sel_beams.any(dim=1)
    img_idx = torch.where(sel_beams, power_beams,
                          torch.tensor(float('-inf'),device=device,dtype=power_beams.dtype)).argmax(dim=1)
    range_img = (rbins_filt_vec[img_idx] * has_pt).reshape(Na,Ne)
    reflect_img = (power_beams.gather(1,img_idx[:,None]).squeeze(1) * has_pt).reshape(Na,Ne)
    coords_beams = coords.permute(1,2,0,3).reshape(Na*Ne,Nr,3)
    xyz_img = (coords_beams[torch.arange(Na*Ne,device=device),img_idx,:]
               * has_pt[:,None]).reshape(Na,Ne,3)

    # back to [Nr,Na,Ne] so points come out in the same order as v1
    detect_tot = sel_beams.reshape(Na,Ne,Nr).permute(2,0,1)
    detect_pfa_tot = pfa_beams.reshape(Na,Ne,Nr).permute(2,0,1)

    print(f"Shape of xyz_img: {xyz_img.shape}")
    print(detect_tot.shape)
    print(detect_tot.dtype)
    intensity = data_sqld[detect_tot]
    coords = coords[detect_tot,:]
    pcd_pfa = detect_pfa_tot[detect_tot]

    # range/az/el index of every point in the uncropped datacube
    pt_idx = torch.nonzero(detect_tot)      # [N,3] in cropped grid
    ptc_idx = torch.stack((valid_r_idx[pt_idx[:,0]],
                           valid_az_idx[pt_idx[:,1]],
                           pt_idx[:,2]),dim=1)

    if show_plots:
        plt.figure()
        plt.imshow(np.flipud(range_img.cpu().numpy().transpose()),cmap='turbo',resample=False)
        # set the y-axis origin to be at the bottom
        plt.gca().invert_yaxis()
        plt.colorbar()
        plt.title(f"Range Image ({args.select})")

        plt.figure()
        plt.imshow(np.flipud(reflect_img.cpu().numpy().transpose()),cmap='turbo',resample=False)
        # set the y-axis origin to be at the bottom
        plt.gca().invert_yaxis()
        plt.colorbar()
        plt.title(f"Reflectivity Image ({args.select})")

    # # apply hard threshold to the data for further filtering
    # coords = coords.reshape(-1,3)
    # data_mag = torch.abs(data_rc)
    # intensity = (20*torch.log10(data_mag / torch.max(data_mag))).reshape(-1,)
    # valid_intensity = intensity >= hard_thresh
    # intensity = intensity[valid_intensity]
    # coords = coords[valid_intensity,:]

    print(f"Shape of ptc data: {intensity.shape}")
    print(f"Shape of coords: {coords.shape}")
    print(f"Shape of pcd pfa values: {pcd_pfa.shape}")


    '''
    View Point Cloud
    '''
    ptc_ranges = np.linalg.norm(coords.cpu().numpy().reshape((-1, 3)),axis=1)

    if show_plots and coords.shape[0] > 0:
        import open3d as o3d
        # colors = range2color(coords)
        colors = reflect2color(intensity.cpu().numpy())

        # create point cloud and coordinate axes geometries
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(coords.cpu().numpy().reshape((-1, 3))))  # type: ignore
        cloud.colors = o3d.utility.Vector3dVector(colors)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            1.0)  # type: ignore

        # initialize visualizer and rendering options
        vis = o3d.visualization.Visualizer()  # type: ignore

        vis.create_window()
        vis.add_geometry(cloud)
        # vis.add_geometry(axes)
        ropt = vis.get_render_option()
        ropt.point_size = 1.5
        ropt.background_color = np.asarray([0, 0, 0])

        # initialize camera settings
        ctr = vis.get_view_control()
        ctr.set_zoom(0.1)
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([1, 0, 0])

        # run visualizer main loop
        print("Press Q or Escape to exit")
        vis.run()
        vis.destroy_window()

    '''
    Save all the important variables in a numpy dictionary
    '''
    if args.save:
        save_dir = args.save_dir if args.save_dir else radarDir
        # check if directory exists, if not create it
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        save_name = args.save_name
        data_dict = {
            'range_image': range_img.cpu().numpy(),
            'reflectivity_image':reflect_img.cpu().numpy(),
            'range_image_xyz': xyz_img.cpu().numpy(),
            'ptc_xyz': coords.cpu().numpy(),
            'ptc_range': ptc_ranges,
            'ptc_reflect': intensity.cpu().numpy(),
            # added in v2
            'ptc_pfa': pcd_pfa.cpu().numpy(),
            'ptc_idx': ptc_idx.cpu().numpy(),       # [N,3] range/az/el index, uncropped cube
            'select_mode': args.select,
            'cfar_params': {'detector': args.detector, 'floor_db': args.floor_db,
                            'leading_win': args.cfar_lead, 'lagging_win': args.cfar_lag,
                            'guard_win': args.cfar_guard, 'pfa': list(args.pfa),
                            'max_peaks': args.max_peaks},
            'crop_params': {'rmin': rmin, 'rmax': rmax, 'azmin': azmin, 'azmax': azmax,
                            'height_above_ground': args.height},
            'source_file': os.path.abspath(filePath),
        }
        print(f"Saving data dictionary with keys: {data_dict.keys()} to {os.path.join(save_dir,save_name)}")
        np.save(os.path.join(save_dir,save_name), data_dict, allow_pickle=True)

    # 'range_image': np.flipud(range_img.cpu().numpy().transpose()),
    # 'reflectivity_image': np.flipud(reflect_img.cpu().numpy().transpose()),
    # 'range_image_xyz': np.flipud(xyz_img.permute((1,0,2)).cpu().numpy()),

    if show_plots:
        plt.show()
