# v5 copy (2026-11-21, held-out sets 17-26): calibration 11/13, scenes from data5, RGB-D from sean_phone_detection_result5, out data5_2d. Original point_offsets_2d.py untouched.
'''
Per-point 2D specular offset for the cross-shaped (azimuth x elevation) reflection pattern.
  u = beam direction radar->point, n = cloth surface normal from RealSense depth (same normals() as extract_geometry.py)
  d_az = atan2(u_x,u_z) - atan2(n_x,n_z) ,  d_el = atan2(u_y,u_z) - atan2(n_y,n_z)   (deg, camera frame: x right, y down, z forward)
  the board pattern was measured as a function of exactly these two numbers (radar beam vs board normal), so d_az/d_el index it directly.
  out: data5_2d/<scene>.npz  xy, db, label, inc, daz, del   (sets 1-10 from data4/scenes, sets 11-16 from data4_new/scenes)
  python3 results_unseen_test/point_offsets_2d.py 2.5m_c01 ...
'''
import sys, os, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,'.'); sys.path.insert(0,'..')
from extract_geometry import normals
from visualize_rgbd_radar_v1 import load, apply_T
calib=load(os.path.expanduser('~/mnt/Lab/rgbd_radar_calib_11_13_26.npy')); T_inv=np.linalg.inv(calib['T_rgbd_to_radar_raw'])
for s in sys.argv[1:]:
    src='data5'
    d=np.load(f'{src}/scenes/{s}.npz'); xyz=d['xyz']
    rg=load(f'../sean_phone_detection_result5/{s}/rgbd_data.npy'); R,t=rg['depth_to_color']['R'],rg['depth_to_color']['t']
    S,n=normals(rg['range_image_xyz']); S=S@R.T+t; n=n@R.T
    o=apply_T(T_inv,np.array([[0.0,0.0,calib['radar_angle_correction']['height_m']]]))@R.T+t
    u=xyz-o; u=u/np.linalg.norm(u,axis=1)[:,None]
    _,kk=cKDTree(S).query(xyz,k=8); nk=n[kk]; nk=nk*np.sign((nk*u[:,None,:]).sum(-1,keepdims=True)); nm=nk.mean(1); nm/=np.linalg.norm(nm,axis=1,keepdims=True)
    inc=np.degrees(np.arccos(np.clip((nm*u).sum(1),0,1)))
    daz=np.degrees(np.arctan2(u[:,0],u[:,2])-np.arctan2(nm[:,0],nm[:,2])); dele=np.degrees(np.arctan2(u[:,1],u[:,2])-np.arctan2(nm[:,1],nm[:,2]))
    np.savez_compressed(f'data5_2d/{s}.npz',xy=xyz[:,:2],z=xyz[:,2],db=d['db'],label=d['label'],inc=inc,daz=daz,dele=dele)
    print(s,'pts',len(xyz),'median inc %.1f | median |daz| %.1f |del| %.1f'%(np.median(inc),np.median(abs(daz)),np.median(abs(dele))),flush=True)
